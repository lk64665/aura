// src/config/constants.js
// ============================================================
//  Aura — GST Reconciliation Engine Constants
//  All GST-specific rules per Indian tax law
// ============================================================

"use strict";

/**
 * GST Return Types
 */
const GST_RETURN_TYPE = Object.freeze({
  GSTR1: "GSTR-1",   // Outward supplies (sales)
  GSTR2B: "GSTR-2B", // Auto-drafted ITC (purchase reconciliation)
  GSTR3B: "GSTR-3B", // Monthly summary return
});

/**
 * Invoice types as per GSTN specification
 */
const INVOICE_TYPE = Object.freeze({
  B2B: "B2B",         // Business-to-business
  B2C_LARGE: "B2CL",  // B2C large (>₹2.5L inter-state)
  B2C_SMALL: "B2CS",  // B2C small (aggregate)
  CDNR: "CDNR",       // Credit/Debit notes (registered)
  CDNUR: "CDNUR",     // Credit/Debit notes (unregistered)
  EXP: "EXP",         // Exports
  NIL: "NIL",         // Nil rated supplies
});

/**
 * Reconciliation match status codes
 */
const MATCH_STATUS = Object.freeze({
  EXACT: "EXACT",           // Perfect match on GSTIN + invoice no + amount
  FUZZY: "FUZZY",           // Fuzzy vendor name match, amounts reconcile
  AMOUNT_MISMATCH: "AMOUNT_MISMATCH", // Vendor matched, amount differs
  MISSING_IN_2B: "MISSING_IN_2B",     // Present in sales, absent in GSTR-2B
  MISSING_IN_BOOKS: "MISSING_IN_BOOKS", // Present in GSTR-2B, absent in books
  GSTIN_MISMATCH: "GSTIN_MISMATCH",   // GSTIN doesn't match
  DUPLICATE: "DUPLICATE",             // Duplicate invoice detected
});

/**
 * GST Rates valid in India (as of FY 2024-25)
 */
const VALID_GST_RATES = new Set([0, 0.1, 0.25, 1.5, 3, 5, 6, 7.5, 12, 18, 28]);

/**
 * Fuzzy matching thresholds
 */
const FUZZY_CONFIG = Object.freeze({
  EXACT_THRESHOLD: 1.0,
  HIGH_CONFIDENCE: 0.90,  // ≥90% → treat as match, flag for review
  LOW_CONFIDENCE: 0.75,   // 75–89% → possible match, requires manual review
  REJECT_THRESHOLD: 0.75, // <75% → no match
  AMOUNT_TOLERANCE_PERCENT: 0.01, // ±1% amount variance allowed (rounding)
  AMOUNT_TOLERANCE_ABSOLUTE: 2,   // ±₹2 absolute tolerance
});

/**
 * Performance tuning — pipeline batch sizes
 */
const PIPELINE_CONFIG = Object.freeze({
  PARSE_BATCH_SIZE: 500,        // rows parsed per tick
  MATCH_BATCH_SIZE: 250,        // invoices matched per worker task
  LEDGER_BATCH_SIZE: 100,       // ledger entries written per batch
  MAX_CONCURRENT_WORKERS: 8,    // Bull concurrency per queue
  STREAM_HIGH_WATER_MARK: 1000, // Node.js stream buffer
  WORKER_TIMEOUT_MS: 30_000,    // per-job timeout
});

/**
 * GSTR-1 HSN summary — minimum turnover thresholds
 */
const GSTR1_HSN_MANDATORY_TURNOVER = 5_00_00_000; // ₹5 Cr — 8-digit HSN required

module.exports = {
  GST_RETURN_TYPE,
  INVOICE_TYPE,
  MATCH_STATUS,
  VALID_GST_RATES,
  FUZZY_CONFIG,
  PIPELINE_CONFIG,
  GSTR1_HSN_MANDATORY_TURNOVER,
};
