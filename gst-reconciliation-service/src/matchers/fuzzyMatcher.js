// src/matchers/fuzzyMatcher.js
// ============================================================
//  Aura — Fuzzy Logic Reconciliation Matcher
//
//  Algorithm: Multi-dimensional weighted similarity scoring
//  ─────────────────────────────────────────────────────────
//  Score = Σ(weight_i × similarity_i) across dimensions:
//    1. GSTIN match          (weight: 0.35) — hard identifier
//    2. Invoice number       (weight: 0.25) — semi-hard
//    3. Vendor name          (weight: 0.20) — fuzzy (Jaro-Winkler + token sort)
//    4. Amount               (weight: 0.15) — tolerance-based
//    5. Invoice date         (weight: 0.05) — ±N days window
//
//  Handles common Indian MSME discrepancies:
//    - "RELIANCE INDUSTRIES LTD" vs "Reliance Ind." vs "RILTD"
//    - Invoice "INV-2024-001" vs "INV2024001" vs "2024/001"
//    - ₹ rounding differences (paise-level)
//    - Tally vs Busy vs SAP invoice number formats
// ============================================================

"use strict";

const { search: fuzzySearch } = require("fast-fuzzy");
const { MATCH_STATUS, FUZZY_CONFIG } = require("../config/constants");

// ── String utilities ──────────────────────────────────────────

/**
 * Normalise a vendor name for fuzzy comparison.
 * Strips legal suffixes, punctuation, extra whitespace.
 */
function normaliseVendorName(name) {
  if (!name || typeof name !== "string") return "";
  return name
    .toUpperCase()
    .replace(/\b(PVT|LTD|LIMITED|PRIVATE|INDIA|INDUSTRIES|ENTERPRISES|TRADING|CO|CORP|INC|LLC|LLP)\b\.?/g, "")
    .replace(/[^A-Z0-9\s]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Normalise an invoice number — strip separators, upper-case.
 * "INV-2024-001" → "INV2024001", "2024/001" → "2024001"
 */
function normaliseInvoiceNumber(invNo) {
  if (!invNo || typeof invNo !== "string") return "";
  return invNo.toUpperCase().replace(/[\s\-\/\\_.]/g, "");
}

// ── Jaro-Winkler similarity (O(n) — fast for short strings) ──

function jaroSimilarity(s1, s2) {
  if (s1 === s2) return 1;
  if (!s1 || !s2) return 0;

  const matchDistance = Math.floor(Math.max(s1.length, s2.length) / 2) - 1;
  if (matchDistance < 0) return 0;

  const s1Matches = new Array(s1.length).fill(false);
  const s2Matches = new Array(s2.length).fill(false);
  let matches = 0;
  let transpositions = 0;

  for (let i = 0; i < s1.length; i++) {
    const start = Math.max(0, i - matchDistance);
    const end   = Math.min(i + matchDistance + 1, s2.length);
    for (let j = start; j < end; j++) {
      if (s2Matches[j] || s1[i] !== s2[j]) continue;
      s1Matches[i] = true;
      s2Matches[j] = true;
      matches++;
      break;
    }
  }

  if (matches === 0) return 0;

  const s1Matched = s1.split("").filter((_, i) => s1Matches[i]);
  const s2Matched = s2.split("").filter((_, i) => s2Matches[i]);
  transpositions = s1Matched.filter((c, i) => c !== s2Matched[i]).length / 2;

  return (matches / s1.length + matches / s2.length + (matches - transpositions) / matches) / 3;
}

function jaroWinklerSimilarity(s1, s2, prefixScale = 0.1) {
  const jaro = jaroSimilarity(s1, s2);
  let prefix = 0;
  for (let i = 0; i < Math.min(s1.length, s2.length, 4); i++) {
    if (s1[i] === s2[i]) prefix++;
    else break;
  }
  return jaro + prefix * prefixScale * (1 - jaro);
}

// ── Token-sort ratio (handles word order variation) ───────────

function tokenSortSimilarity(a, b) {
  const sortedA = a.split(" ").sort().join(" ");
  const sortedB = b.split(" ").sort().join(" ");
  return jaroWinklerSimilarity(sortedA, sortedB);
}

/**
 * Combined vendor name similarity.
 * Returns max of: JW on full string, JW on sorted tokens, fast-fuzzy.
 */
function vendorNameSimilarity(nameA, nameB) {
  const a = normaliseVendorName(nameA);
  const b = normaliseVendorName(nameB);
  if (!a || !b) return 0;
  if (a === b) return 1;

  const jw = jaroWinklerSimilarity(a, b);
  const ts = tokenSortSimilarity(a, b);

  // fast-fuzzy for abbreviation matching ("RILTD" ↔ "RELIANCE IND")
  const [fastResult] = fuzzySearch(a, [b], { returnMatchData: true });
  const ff = fastResult ? fastResult.score : 0;

  return Math.max(jw, ts, ff);
}

// ── Amount similarity ─────────────────────────────────────────

function amountSimilarity(amtA, amtB) {
  if (amtA === amtB) return 1;
  const diff = Math.abs(amtA - amtB);
  const pctDiff = amtA > 0 ? diff / amtA : 1;
  if (diff <= FUZZY_CONFIG.AMOUNT_TOLERANCE_ABSOLUTE) return 1;
  if (pctDiff <= FUZZY_CONFIG.AMOUNT_TOLERANCE_PERCENT) return 0.95;
  if (pctDiff <= 0.05) return 0.5;   // within 5% — flag
  return 0;
}

// ── Invoice number similarity ─────────────────────────────────

function invoiceNumberSimilarity(invA, invB) {
  const a = normaliseInvoiceNumber(invA);
  const b = normaliseInvoiceNumber(invB);
  if (!a || !b) return 0;
  if (a === b) return 1;
  // One might have leading zeros or a prefix difference
  const stripped = jaroWinklerSimilarity(a, b);
  return stripped;
}

// ── Date proximity (within N days) ───────────────────────────

function dateSimilarity(dateStrA, dateStrB, windowDays = 5) {
  try {
    const parse = (d) => {
      const [dd, mm, yyyy] = d.split("-").map(Number);
      return new Date(yyyy, mm - 1, dd);
    };
    const a = parse(dateStrA);
    const b = parse(dateStrB);
    const diffDays = Math.abs((a - b) / 86400000);
    if (diffDays === 0) return 1;
    if (diffDays <= windowDays) return 1 - (diffDays / windowDays) * 0.3;
    return 0;
  } catch {
    return 0;
  }
}

// ── Dimension weights ─────────────────────────────────────────

const WEIGHTS = Object.freeze({
  gstin:         0.35,
  invoiceNumber: 0.25,
  vendorName:    0.20,
  amount:        0.15,
  date:          0.05,
});

// ── Core match function ───────────────────────────────────────

/**
 * scorePair
 * Computes a weighted similarity score [0–1] between a sales invoice
 * and a GSTR-2B entry.
 *
 * @param {object} salesInv   — normalised sales invoice
 * @param {object} gstr2bInv  — normalised GSTR-2B record
 * @returns {{ score: number, dimensions: object }}
 */
function scorePair(salesInv, gstr2bInv) {
  const gstinScore = salesInv.sellerGSTIN === gstr2bInv.supplierGSTIN ? 1 : 0;

  const dimensions = {
    gstin:         gstinScore,
    invoiceNumber: invoiceNumberSimilarity(salesInv.invoiceNumber, gstr2bInv.invoiceNumber),
    vendorName:    vendorNameSimilarity(salesInv.sellerName, gstr2bInv.supplierName),
    amount:        amountSimilarity(salesInv.taxableAmount, gstr2bInv.taxableAmount),
    date:          dateSimilarity(salesInv.invoiceDate, gstr2bInv.invoiceDate),
  };

  const score = Object.entries(WEIGHTS).reduce(
    (sum, [dim, w]) => sum + w * dimensions[dim], 0
  );

  return { score, dimensions };
}

/**
 * classifyScore
 * Maps a numeric score → MATCH_STATUS
 */
function classifyScore(score, dimensions) {
  if (score >= FUZZY_CONFIG.EXACT_THRESHOLD) return MATCH_STATUS.EXACT;

  // GSTIN mismatch is a hard disqualifier
  if (dimensions.gstin < 1) {
    if (score >= FUZZY_CONFIG.LOW_CONFIDENCE) return MATCH_STATUS.GSTIN_MISMATCH;
    return MATCH_STATUS.MISSING_IN_2B;
  }

  // Amount diverges significantly
  if (dimensions.amount === 0) return MATCH_STATUS.AMOUNT_MISMATCH;

  if (score >= FUZZY_CONFIG.HIGH_CONFIDENCE) return MATCH_STATUS.FUZZY;
  if (score >= FUZZY_CONFIG.LOW_CONFIDENCE)  return MATCH_STATUS.FUZZY;

  return MATCH_STATUS.MISSING_IN_2B;
}

// ── Batch matcher ─────────────────────────────────────────────

/**
 * matchBatch
 * Matches a batch of sales invoices against ALL GSTR-2B records.
 *
 * Algorithm: O(N × M) with early-exit on exact match.
 * For production at scale: use GSTIN-bucketed Map to reduce to O(N × M/K)
 * where K = number of unique GSTINs.
 *
 * @param {object[]} salesBatch    — sales invoices
 * @param {Map<string, object[]>}  gstr2bByGSTIN — GSTR-2B records bucketed by GSTIN
 * @param {Set<string>}            matchedGSTR2BIds — already-matched 2B IDs
 * @returns {object[]} matchResults
 */
function matchBatch(salesBatch, gstr2bByGSTIN, matchedGSTR2BIds) {
  const results = [];

  for (const salesInv of salesBatch) {
    // Step 1: Get candidates from same GSTIN bucket (massive speedup)
    const candidates = gstr2bByGSTIN.get(salesInv.sellerGSTIN) || [];

    let bestScore = -1;
    let bestCandidate = null;
    let bestDimensions = null;

    for (const gstr2bInv of candidates) {
      if (matchedGSTR2BIds.has(gstr2bInv._matchId)) continue;

      const { score, dimensions } = scorePair(salesInv, gstr2bInv);

      if (score > bestScore) {
        bestScore = score;
        bestCandidate = gstr2bInv;
        bestDimensions = dimensions;
      }

      // Early exit on perfect match
      if (score >= FUZZY_CONFIG.EXACT_THRESHOLD) break;
    }

    const status = bestScore >= FUZZY_CONFIG.LOW_CONFIDENCE
      ? classifyScore(bestScore, bestDimensions)
      : MATCH_STATUS.MISSING_IN_2B;

    if (
      bestCandidate &&
      bestScore >= FUZZY_CONFIG.LOW_CONFIDENCE &&
      status !== MATCH_STATUS.MISSING_IN_2B
    ) {
      matchedGSTR2BIds.add(bestCandidate._matchId);
    }

    results.push({
      salesInvoice:      salesInv,
      gstr2bMatch:       bestScore >= FUZZY_CONFIG.LOW_CONFIDENCE ? bestCandidate : null,
      matchScore:        Math.round(Math.max(0, bestScore) * 10000) / 100, // as percentage
      matchStatus:       status,
      scoreDimensions:   bestDimensions,
      requiresReview:    status === MATCH_STATUS.FUZZY || status === MATCH_STATUS.AMOUNT_MISMATCH,
    });
  }

  return results;
}

/**
 * buildGSTR2BIndex
 * Builds a GSTIN-bucketed Map for O(1) candidate lookup.
 *
 * @param {object[]} gstr2bRecords
 * @returns {Map<string, object[]>}
 */
function buildGSTR2BIndex(gstr2bRecords) {
  const index = new Map();
  for (let i = 0; i < gstr2bRecords.length; i++) {
    const rec = { ...gstr2bRecords[i], _matchId: `2b_${i}` };
    const key = rec.supplierGSTIN;
    if (!index.has(key)) index.set(key, []);
    index.get(key).push(rec);
  }
  return index;
}

/**
 * findUnmatchedGSTR2B
 * Returns GSTR-2B entries that were never matched (potential ITC missed).
 */
function findUnmatchedGSTR2B(gstr2bByGSTIN, matchedGSTR2BIds) {
  const unmatched = [];
  for (const candidates of gstr2bByGSTIN.values()) {
    for (const rec of candidates) {
      if (!matchedGSTR2BIds.has(rec._matchId)) {
        unmatched.push({ gstr2bEntry: rec, matchStatus: MATCH_STATUS.MISSING_IN_BOOKS });
      }
    }
  }
  return unmatched;
}

module.exports = {
  matchBatch,
  buildGSTR2BIndex,
  findUnmatchedGSTR2B,
  scorePair,
  classifyScore,
  normaliseVendorName,
  normaliseInvoiceNumber,
  vendorNameSimilarity,
  amountSimilarity,
  WEIGHTS,
};
