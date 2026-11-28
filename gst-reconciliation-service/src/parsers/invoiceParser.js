// src/parsers/invoiceParser.js
// ============================================================
//  Aura — Invoice File Parser
//  Streams CSV/JSON → normalised InvoiceRecord objects.
//  Uses Node.js Transform streams to handle 10K inv/sec.
// ============================================================

"use strict";

const { parse: csvParse } = require("csv-parse");
const { Transform, Readable, Writable } = require("stream");
const { pipeline } = require("stream/promises");
const { PIPELINE_CONFIG } = require("../config/constants");
const logger = require("../utils/logger");

// ── Field name normalisation maps ─────────────────────────────

const CSV_FIELD_MAP = {
  // Common variations of field names from different accounting software
  seller_gstin: "sellerGSTIN", sellergstin: "sellerGSTIN", "seller gstin": "sellerGSTIN",
  seller_name: "sellerName", sellername: "sellerName", "seller name": "sellerName",
  buyer_gstin: "buyerGSTIN", buyergstin: "buyerGSTIN", "buyer gstin": "buyerGSTIN",
  buyer_name: "buyerName", buyername: "buyerName", "buyer name": "buyerName",
  invoice_no: "invoiceNumber", invoiceno: "invoiceNumber", inv_no: "invoiceNumber", "invoice number": "invoiceNumber",
  invoice_date: "invoiceDate", invoicedate: "invoiceDate", "invoice date": "invoiceDate",
  invoice_type: "invoiceType", invoicetype: "invoiceType", type: "invoiceType",
  hsn: "hsnCode", hsn_code: "hsnCode", "hsn code": "hsnCode", sac: "hsnCode",
  taxable_value: "taxableAmount", taxablevalue: "taxableAmount", "taxable amount": "taxableAmount",
  igst_amount: "igst", igst: "igst",
  cgst_amount: "cgst", cgst: "cgst",
  sgst_amount: "sgst", sgst: "sgst",
  cess_amount: "cess", cess: "cess",
  total_value: "totalAmount", totalvalue: "totalAmount", total: "totalAmount",
  gst_rate: "gstRate", gstrate: "gstRate", "gst rate": "gstRate", rate: "gstRate",
  place_of_supply: "placeOfSupply", placeofsupply: "placeOfSupply", "place of supply": "placeOfSupply",
  reverse_charge: "reverseCharge", reversecharge: "reverseCharge",
};

// ── Normalise a raw row from CSV/JSON ─────────────────────────

function normaliseRow(raw) {
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("Invoice row must be an object");
  }
  const out = {};
  for (const [key, value] of Object.entries(raw)) {
    const header = key.toLowerCase().trim().replace(/\s+/g, " ");
    const canonical = Object.values(CSV_FIELD_MAP).find((name) => name.toLowerCase() === header);
    const normKey = CSV_FIELD_MAP[header] || CSV_FIELD_MAP[header.replace(/ /g, "_")] || canonical || key;
    out[normKey] = typeof value === "string" ? value.trim() : value;
  }

  // Coerce numeric fields
  const numericFields = ["taxableAmount", "igst", "cgst", "sgst", "cess", "totalAmount", "gstRate"];
  for (const f of numericFields) {
    if (out[f] !== undefined && out[f] !== "") {
      const n = Number(String(out[f]).replace(/,/g, ""));
      if (!Number.isFinite(n)) throw new Error(`Invalid numeric value for ${f}`);
      out[f] = Math.round(n * 100) / 100;
    }
  }

  // Upper-case GSTIN
  if (out.sellerGSTIN) out.sellerGSTIN = out.sellerGSTIN.toUpperCase();
  if (out.buyerGSTIN)  out.buyerGSTIN  = out.buyerGSTIN.toUpperCase();

  return out;
}

// ── Batch Transform stream ────────────────────────────────────

class BatchTransform extends Transform {
  constructor(batchSize = PIPELINE_CONFIG.PARSE_BATCH_SIZE) {
    super({ objectMode: true, writableHighWaterMark: PIPELINE_CONFIG.STREAM_HIGH_WATER_MARK, readableHighWaterMark: 1 });
    this._batch = [];
    this._batchSize = batchSize;
    this._rowIndex = 0;
    this._errors = [];
  }

  _transform(row, _enc, cb) {
    this._rowIndex++;
    try {
      const normalised = normaliseRow(row);
      this._batch.push(normalised);
      if (this._batch.length >= this._batchSize) {
        this.push(this._batch.splice(0));
      }
    } catch (err) {
      this._errors.push({ row: this._rowIndex, error: err.message });
    }
    cb();
  }

  _flush(cb) {
    if (this._batch.length > 0) {
      this.push(this._batch.splice(0));
    }
    cb();
  }

  get errors() { return this._errors; }
  get rowCount() { return this._rowIndex; }
}

// ── Public API ────────────────────────────────────────────────

/**
 * parseCSVStream
 * Streams a CSV buffer/readable → async generator of record batches.
 *
 * @param {Buffer|Readable} input
 * @param {{ onBatch: (batch: object[]) => Promise<void>, onError?: Function }} opts
 * @returns {Promise<{ totalRows: number, parseErrors: object[] }>}
 */
async function parseCSVStream(input, { onBatch, onError } = {}) {
  const csvParser = csvParse({
    columns: true,          // first row = headers
    trim: true,
    skip_empty_lines: true,
    relax_column_count: true,
    cast: false,            // we handle type coercion ourselves
    bom: true,              // handle UTF-8 BOM (common from Tally/Busy)
  });

  const batcher = new BatchTransform();

  const source = Buffer.isBuffer(input)
    ? Readable.from(input)
    : input;

  // Await each batch in a Writable so downstream work applies backpressure.
  const sink = new Writable({
    objectMode: true,
    highWaterMark: 1,
    write(batch, _encoding, callback) {
      Promise.resolve()
        .then(() => onBatch(batch))
        .catch((err) => {
          if (onError) onError(err);
          else logger.error("Batch processing error", { err: err.message });
        })
        .then(() => callback(), callback);
    },
  });

  await pipeline(source, csvParser, batcher, sink);

  return {
    totalRows: batcher.rowCount,
    parseErrors: batcher.errors,
  };
}

/**
 * parseJSONInvoices
 * Parses a JSON buffer containing an array of invoice records.
 * Handles both flat arrays and GSTN portal envelope format.
 *
 * @param {Buffer|string} input
 * @param {{ onBatch: Function }} opts
 * @returns {Promise<{ totalRows: number, parseErrors: object[] }>}
 */
async function parseJSONInvoices(input, { onBatch } = {}) {
  const raw = typeof input === "string" ? input : input.toString("utf-8");
  const parsed = JSON.parse(raw);

  // Handle GSTN portal wrapped format: { data: { invoices: [...] } }
  let invoices = Array.isArray(parsed)
    ? parsed
    : parsed?.data?.invoices || parsed?.invoices || [];

  if (!Array.isArray(invoices) || invoices.length === 0) {
    throw new Error("No invoice array found in JSON. Expected top-level array or { invoices: [] }");
  }

  const errors = [];
  let totalRows = 0;

  for (let i = 0; i < invoices.length; i += PIPELINE_CONFIG.PARSE_BATCH_SIZE) {
    const batch = invoices
      .slice(i, i + PIPELINE_CONFIG.PARSE_BATCH_SIZE)
      .map((row, idx) => {
        try {
          totalRows++;
          return normaliseRow(row);
        } catch (err) {
          errors.push({ row: i + idx + 1, error: err.message });
          return null;
        }
      })
      .filter(Boolean);

    if (batch.length > 0) {
      await onBatch(batch);
    }
  }

  return { totalRows, parseErrors: errors };
}

/**
 * parseUploadedFile
 * Auto-detects file type and routes to correct parser.
 *
 * @param {Buffer} buffer
 * @param {string} mimeType - 'text/csv' | 'application/json'
 * @param {object} opts
 */
async function parseUploadedFile(buffer, mimeType, opts) {
  if (mimeType === "text/csv" || mimeType === "application/vnd.ms-excel") {
    return parseCSVStream(buffer, opts);
  }
  if (mimeType === "application/json") {
    return parseJSONInvoices(buffer, opts);
  }
  throw new Error(`Unsupported file type: ${mimeType}. Accepted: text/csv, application/json`);
}

module.exports = { parseCSVStream, parseJSONInvoices, parseUploadedFile, normaliseRow };
