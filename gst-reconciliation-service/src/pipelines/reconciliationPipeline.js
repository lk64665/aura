// src/pipelines/reconciliationPipeline.js
// ============================================================
//  Aura — GST Reconciliation Pipeline
//
//  Clean Architecture Orchestrator:
//    Parser → Validator → Matcher → Generator → Ledger
//
//  Designed for 10,000 invoices/second throughput using:
//    • Streaming parsers (no full-file memory load)
//    • Batched processing with Bull queues
//    • GSTIN-bucketed index for O(N×M/K) matching
//    • Async ledger commits after successful reconciliation
// ============================================================

"use strict";

const Bull = require("bull");
const { parseUploadedFile } = require("../parsers/invoiceParser");
const { validateSalesInvoices, validateGSTR2B } = require("../validators/invoiceSchema");
const {
  buildGSTR2BIndex,
  matchBatch,
  findUnmatchedGSTR2B,
} = require("../matchers/fuzzyMatcher");
const { generateGSTR1Summary } = require("../generators/gstr1Generator");
const { batchRecordEntries }   = require("../ledger/immutableLedger");
const { PIPELINE_CONFIG, MATCH_STATUS } = require("../config/constants");
const logger = require("../utils/logger");

// ── Bull queue setup ──────────────────────────────────────────

let reconcileQueue;

function getQueue() {
  if (!reconcileQueue) {
    reconcileQueue = new Bull("gst-reconciliation", {
      redis: { url: process.env.REDIS_URL || "redis://localhost:6379" },
      defaultJobOptions: {
        timeout:  PIPELINE_CONFIG.WORKER_TIMEOUT_MS,
        attempts: 3,
        backoff:  { type: "exponential", delay: 2000 },
        removeOnComplete: { count: 500 },
        removeOnFail:     { count: 200 },
      },
    });
  }
  return reconcileQueue;
}

// ── Result accumulator (thread-safe via closure) ──────────────

function createAccumulator() {
  const results = {
    exact:         [],
    fuzzy:         [],
    amountMismatch:[],
    missingIn2B:   [],
    missingInBooks:[],
    gstinMismatch: [],
    duplicates:    [],
    errors:        [],
  };

  return {
    push(matchResult) {
      switch (matchResult.matchStatus) {
        case MATCH_STATUS.EXACT:           results.exact.push(matchResult);          break;
        case MATCH_STATUS.FUZZY:           results.fuzzy.push(matchResult);          break;
        case MATCH_STATUS.AMOUNT_MISMATCH: results.amountMismatch.push(matchResult); break;
        case MATCH_STATUS.MISSING_IN_2B:   results.missingIn2B.push(matchResult);   break;
        case MATCH_STATUS.MISSING_IN_BOOKS:results.missingInBooks.push(matchResult); break;
        case MATCH_STATUS.GSTIN_MISMATCH:  results.gstinMismatch.push(matchResult); break;
        case MATCH_STATUS.DUPLICATE:       results.duplicates.push(matchResult);    break;
        default: break;
      }
    },
    pushAll(arr) { arr.forEach((r) => this.push(r)); },
    pushError(e) { results.errors.push(e); },
    get() { return results; },
    summary() {
      return {
        totalMatched:    results.exact.length + results.fuzzy.length,
        exactMatches:    results.exact.length,
        fuzzyMatches:    results.fuzzy.length,
        amountMismatches:results.amountMismatch.length,
        missingIn2B:     results.missingIn2B.length,
        missingInBooks:  results.missingInBooks.length,
        gstinMismatches: results.gstinMismatch.length,
        duplicates:      results.duplicates.length,
        errors:          results.errors.length,
      };
    },
  };
}

// ── Duplicate detection ───────────────────────────────────────

function deduplicateInvoices(invoices) {
  const seen = new Map();
  const unique = [];
  const dupes = [];

  for (const inv of invoices) {
    const key = `${inv.sellerGSTIN}|${inv.invoiceNumber}|${inv.taxableAmount}`;
    if (seen.has(key)) {
      dupes.push({ ...inv, matchStatus: MATCH_STATUS.DUPLICATE, duplicateOf: seen.get(key) });
    } else {
      seen.set(key, inv.invoiceNumber);
      unique.push(inv);
    }
  }

  return { unique, duplicates: dupes };
}

// ── ITC Summary computation ───────────────────────────────────

function computeITCSummary(matchResults) {
  const eligible   = matchResults.exact.concat(matchResults.fuzzy);
  const ineligible = matchResults.amountMismatch
    .concat(matchResults.gstinMismatch)
    .concat(matchResults.missingIn2B);

  const sumTax = (arr) =>
    arr.reduce(
      (acc, r) => {
        const inv = r.gstr2bMatch || r.salesInvoice;
        acc.igst  += inv?.igst  || 0;
        acc.cgst  += inv?.cgst  || 0;
        acc.sgst  += inv?.sgst  || 0;
        acc.cess  += inv?.cess  || 0;
        return acc;
      },
      { igst: 0, cgst: 0, sgst: 0, cess: 0 }
    );

  const eligibleITC   = sumTax(eligible);
  const ineligibleITC = sumTax(ineligible);

  return {
    eligibleITC: {
      ...eligibleITC,
      total: round2(eligibleITC.igst + eligibleITC.cgst + eligibleITC.sgst + eligibleITC.cess),
    },
    ineligibleITC: {
      ...ineligibleITC,
      total: round2(ineligibleITC.igst + ineligibleITC.cgst + ineligibleITC.sgst + ineligibleITC.cess),
    },
    netITCAvailable: round2(
      eligibleITC.igst + eligibleITC.cgst + eligibleITC.sgst + eligibleITC.cess -
      ineligibleITC.igst - ineligibleITC.cgst - ineligibleITC.sgst - ineligibleITC.cess
    ),
  };
}

const round2 = (n) => Math.round((n + Number.EPSILON) * 100) / 100;

// ── Main pipeline ─────────────────────────────────────────────

/**
 * runReconciliationPipeline
 *
 * Full reconciliation flow:
 *   1. Parse uploaded sales file (streaming)
 *   2. Validate all records (Zod)
 *   3. Deduplicate
 *   4. Load GSTR-2B and build search index
 *   5. Match in batches (fuzzy logic)
 *   6. Find unmatched GSTR-2B entries
 *   7. Generate GSTR-1 compliant summary
 *   8. Commit to immutable ledger
 *   9. Return reconciliation report
 *
 * @param {object} params
 * @param {string}   params.msmeId
 * @param {string}   params.taxPeriod
 * @param {string}   params.financialYear
 * @param {Buffer}   params.salesFileBuffer
 * @param {string}   params.salesFileMimeType
 * @param {object[]} params.gstr2bRecords       - pre-loaded GSTR-2B data
 * @param {number}   [params.annualTurnover]
 * @param {string}   params.recordedBy
 * @param {boolean}  [params.commitToLedger=true]
 * @returns {Promise<ReconciliationReport>}
 */
async function runReconciliationPipeline({
  msmeId,
  taxPeriod,
  financialYear,
  salesFileBuffer,
  salesFileMimeType,
  gstr2bRecords,
  annualTurnover = 0,
  recordedBy,
  commitToLedger = true,
}) {
  const startTime = Date.now();
  logger.info("Reconciliation pipeline started", { msmeId, taxPeriod });

  const acc          = createAccumulator();
  const allSalesInvs = [];
  const parseErrors  = [];

  // ── Step 1: Parse sales file ─────────────────────────────
  const { totalRows, parseErrors: fileErrors } = await parseUploadedFile(
    salesFileBuffer,
    salesFileMimeType,
    {
      onBatch: async (batch) => {
        allSalesInvs.push(...batch);
      },
      onError: (err) => {
        logger.warn("Parse batch error", { err: err.message });
        acc.pushError({ stage: "parse", error: err.message });
      },
    }
  );

  parseErrors.push(...fileErrors);
  logger.info("Parsing complete", { msmeId, totalRows, parseErrorCount: parseErrors.length });

  // ── Step 2: Validate ──────────────────────────────────────
  const { data: validatedData, errors: validationErrors } = validateSalesInvoices({
    msmeId,
    financialYear,
    taxPeriod,
    invoices: allSalesInvs,
  });

  if (validationErrors) {
    logger.error("Sales data validation failed", { msmeId, errors: validationErrors });
    throw Object.assign(new Error("Invoice validation failed"), { validationErrors });
  }

  const invoices = validatedData.invoices;

  // ── Step 3: Deduplicate ───────────────────────────────────
  const { unique: uniqueInvoices, duplicates } = deduplicateInvoices(invoices);
  duplicates.forEach((d) => acc.push(d));
  logger.info("Deduplication complete", { msmeId, unique: uniqueInvoices.length, dupes: duplicates.length });

  // ── Step 4: Build GSTR-2B search index ───────────────────
  const gstr2bIndex = buildGSTR2BIndex(gstr2bRecords);
  const matchedGSTR2BIds = new Set();

  // ── Step 5: Match in batches ──────────────────────────────
  const BATCH = PIPELINE_CONFIG.MATCH_BATCH_SIZE;
  for (let i = 0; i < uniqueInvoices.length; i += BATCH) {
    const batch = uniqueInvoices.slice(i, i + BATCH);
    const batchResults = matchBatch(batch, gstr2bIndex, matchedGSTR2BIds);
    acc.pushAll(batchResults);

    if (i % (BATCH * 10) === 0) {
      logger.debug("Matching progress", { msmeId, processed: i, total: uniqueInvoices.length });
    }
  }

  // ── Step 6: Find unmatched GSTR-2B entries ────────────────
  const unmatchedGSTR2B = findUnmatchedGSTR2B(gstr2bIndex, matchedGSTR2BIds);
  unmatchedGSTR2B.forEach((r) => acc.push(r));

  // ── Step 7: Generate GSTR-1 ──────────────────────────────
  const gstr1Summary = generateGSTR1Summary({
    gstin: uniqueInvoices[0]?.sellerGSTIN || "",
    taxPeriod,
    financialYear,
    invoices: uniqueInvoices,
    annualTurnover,
  });

  // ── Step 8: Commit to immutable ledger ───────────────────
  let ledgerEntry = null;
  if (commitToLedger) {
    [ledgerEntry] = await batchRecordEntries([{
      msmeId,
      entryType: "GST_RECONCILED",
      payload: {
        taxPeriod,
        financialYear,
        summary: acc.summary(),
        itcSummary: computeITCSummary(acc.get()),
        gstr1TotalTaxable: gstr1Summary._meta.totalTaxable,
        gstr1TotalTax: gstr1Summary._meta.totalTaxLiability,
        totalInvoices: invoices.length,
        matchedIds: [...matchedGSTR2BIds].slice(0, 100), // sample for audit
      },
      recordedBy,
    }]);
  }

  // ── Step 9: Build report ──────────────────────────────────
  const elapsed = Date.now() - startTime;
  const throughput = elapsed > 0 ? Math.round((invoices.length / elapsed) * 1000) : 0;

  const report = {
    reconciliationId:  ledgerEntry?.entryId || `rec_${Date.now()}`,
    msmeId,
    taxPeriod,
    financialYear,
    status:            "COMPLETED",
    processedAt:       new Date().toISOString(),
    performance: {
      totalRows,
      uniqueInvoices:  uniqueInvoices.length,
      elapsedMs:       elapsed,
      invoicesPerSecond: throughput,
    },
    summary:           acc.summary(),
    itcSummary:        computeITCSummary(acc.get()),
    gstr1Summary,
    results:           acc.get(),
    parseErrors,
    ledgerChainHash:   ledgerEntry?.chainHash || null,
  };

  logger.info("Reconciliation pipeline complete", {
    msmeId,
    taxPeriod,
    elapsedMs: elapsed,
    throughput: `${throughput} inv/s`,
    summary: acc.summary(),
  });

  return report;
}

/**
 * enqueueReconciliation
 * Queues a reconciliation job for async processing via Bull.
 * Used when file is very large (>10K invoices) to avoid HTTP timeout.
 */
async function enqueueReconciliation(params) {
  const queue = getQueue();
  const job = await queue.add("reconcile", params, {
    jobId: `recon_${params.msmeId}_${Date.now()}`,
  });

  logger.info("Reconciliation job enqueued", { jobId: job.id, msmeId: params.msmeId });
  return { jobId: job.id, status: "QUEUED" };
}

/**
 * setupWorker
 * Registers the Bull worker process for handling queued jobs.
 * Call this in a dedicated worker process, not the web server.
 */
function setupWorker() {
  const queue = getQueue();

  queue.process(
    "reconcile",
    PIPELINE_CONFIG.MAX_CONCURRENT_WORKERS,
    async (job) => {
      logger.info("Processing queued reconciliation job", { jobId: job.id });
      job.progress(5);

      const result = await runReconciliationPipeline(job.data);
      job.progress(100);
      return result;
    }
  );

  queue.on("completed", (job) => {
    logger.info("Reconciliation job completed", { jobId: job.id });
  });

  queue.on("failed", (job, err) => {
    logger.error("Reconciliation job failed", { jobId: job.id, err: err.message });
  });

  logger.info("GST reconciliation worker started");
}

module.exports = {
  runReconciliationPipeline,
  enqueueReconciliation,
  setupWorker,
  computeITCSummary,
  deduplicateInvoices,
};
