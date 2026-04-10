// src/routes/reconciliation.js
// ============================================================
//  Aura — GST Reconciliation REST API Routes
// ============================================================

"use strict";

const express  = require("express");
const multer   = require("multer");
const { runReconciliationPipeline, enqueueReconciliation } = require("../pipelines/reconciliationPipeline");
const { generateGSTR1Summary } = require("../generators/gstr1Generator");
const { verifyChainIntegrity, getAuditTrail } = require("../ledger/immutableLedger");
const { validateSalesInvoices, validateGSTR2B } = require("../validators/invoiceSchema");
const logger   = require("../utils/logger");

const router = express.Router();

// Multer: in-memory, max 50MB (handles ~50K invoices in CSV)
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 50 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const allowed = ["text/csv", "application/json", "application/vnd.ms-excel"];
    if (allowed.includes(file.mimetype)) cb(null, true);
    else cb(new Error(`File type ${file.mimetype} not supported. Use CSV or JSON.`));
  },
});

// ── POST /reconcile — sync (≤5K invoices) ────────────────────

router.post("/reconcile", upload.single("salesFile"), async (req, res) => {
  try {
    const {
      msmeId, taxPeriod, financialYear, annualTurnover,
    } = req.body;

    if (!req.file) {
      return res.status(400).json({ error: "salesFile is required" });
    }

    let gstr2bRecords = [];
    if (req.body.gstr2bData) {
      try {
        gstr2bRecords = JSON.parse(req.body.gstr2bData);
      } catch {
        return res.status(400).json({ error: "gstr2bData must be valid JSON array" });
      }
    }

    const report = await runReconciliationPipeline({
      msmeId,
      taxPeriod,
      financialYear,
      salesFileBuffer:   req.file.buffer,
      salesFileMimeType: req.file.mimetype,
      gstr2bRecords,
      annualTurnover:    parseFloat(annualTurnover) || 0,
      recordedBy:        req.user?.id || "system",
      commitToLedger:    true,
    });

    return res.status(200).json({
      success: true,
      reconciliationId: report.reconciliationId,
      summary: report.summary,
      itcSummary: report.itcSummary,
      performance: report.performance,
      gstr1Summary: report.gstr1Summary,
      ledgerChainHash: report.ledgerChainHash,
    });
  } catch (err) {
    logger.error("Reconciliation error", { err: err.message });
    if (err.validationErrors) {
      return res.status(422).json({ error: "Validation failed", details: err.validationErrors });
    }
    return res.status(500).json({ error: "Reconciliation failed", message: err.message });
  }
});

// ── POST /reconcile/async — queued (large files) ─────────────

router.post("/reconcile/async", upload.single("salesFile"), async (req, res) => {
  try {
    const { msmeId, taxPeriod, financialYear } = req.body;
    const gstr2bRecords = JSON.parse(req.body.gstr2bData || "[]");

    const job = await enqueueReconciliation({
      msmeId, taxPeriod, financialYear,
      salesFileBuffer:   req.file.buffer,
      salesFileMimeType: req.file.mimetype,
      gstr2bRecords,
      recordedBy: req.user?.id || "system",
    });

    return res.status(202).json({
      success:  true,
      jobId:    job.jobId,
      status:   "QUEUED",
      pollUrl:  `/api/v1/gst/reconcile/status/${job.jobId}`,
    });
  } catch (err) {
    logger.error("Async reconciliation enqueue error", { err: err.message });
    return res.status(500).json({ error: err.message });
  }
});

// ── POST /gstr1/generate ──────────────────────────────────────

router.post("/gstr1/generate", express.json({ limit: "20mb" }), async (req, res) => {
  try {
    const { gstin, taxPeriod, financialYear, invoices, annualTurnover } = req.body;

    const { data, errors } = validateSalesInvoices({
      msmeId: req.body.msmeId || gstin,
      financialYear,
      taxPeriod,
      invoices,
    });

    if (errors) {
      return res.status(422).json({ error: "Validation failed", details: errors });
    }

    const gstr1 = generateGSTR1Summary({
      gstin,
      taxPeriod,
      financialYear,
      invoices: data.invoices,
      annualTurnover: parseFloat(annualTurnover) || 0,
    });

    return res.status(200).json({ success: true, gstr1 });
  } catch (err) {
    logger.error("GSTR-1 generation error", { err: err.message });
    return res.status(500).json({ error: err.message });
  }
});

// ── GET /ledger/audit ─────────────────────────────────────────

router.get("/ledger/audit", async (req, res) => {
  try {
    const { msmeId, page = 1, limit = 50, entryType, from, to } = req.query;
    if (!msmeId) return res.status(400).json({ error: "msmeId required" });

    const trail = await getAuditTrail(msmeId, {
      page:  parseInt(page),
      limit: parseInt(limit),
      entryType,
      from,
      to,
    });

    return res.status(200).json({ success: true, ...trail });
  } catch (err) {
    logger.error("Audit trail error", { err: err.message });
    return res.status(500).json({ error: err.message });
  }
});

// ── POST /ledger/verify ───────────────────────────────────────

router.post("/ledger/verify", express.json(), async (req, res) => {
  try {
    const { msmeId, fromSeq, toSeq } = req.body;
    if (!msmeId) return res.status(400).json({ error: "msmeId required" });

    const report = await verifyChainIntegrity(msmeId, {
      fromSeq: fromSeq ? parseInt(fromSeq) : 1,
      toSeq:   toSeq   ? parseInt(toSeq)   : undefined,
    });

    const httpStatus = report.valid ? 200 : 409; // 409 = integrity conflict
    return res.status(httpStatus).json({ success: report.valid, ...report });
  } catch (err) {
    logger.error("Chain verification error", { err: err.message });
    return res.status(500).json({ error: err.message });
  }
});

module.exports = router;
