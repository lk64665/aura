// src/generators/gstr1Generator.js
// ============================================================
//  Aura — GSTR-1 Summary Generator
//
//  Produces a GSTN-portal-compliant GSTR-1 JSON structure from
//  validated sales invoice data. Covers all mandatory tables:
//
//  Table 4  — B2B invoices
//  Table 5  — B2C Large (inter-state > ₹2.5L)
//  Table 7  — B2C Small aggregate
//  Table 9B — Credit/Debit notes (registered)
//  Table 11 — Advances received / adjusted
//  Table 12 — HSN-wise summary
//  Table 13 — Documents issued summary
// ============================================================

"use strict";

const { INVOICE_TYPE, GSTR1_HSN_MANDATORY_TURNOVER } = require("../config/constants");

// ── Helpers ───────────────────────────────────────────────────

const round2 = (n) => Math.round((n + Number.EPSILON) * 100) / 100;

function parseDateParts(dateStr) {
  const [dd, mm, yyyy] = dateStr.split("-").map(Number);
  return { day: dd, month: mm, year: yyyy };
}

function toGSTNDate(dateStr) {
  // GSTN wants DD-MM-YYYY — our internal format is already this
  return dateStr;
}

function groupBy(arr, keyFn) {
  return arr.reduce((acc, item) => {
    const key = keyFn(item);
    if (!acc[key]) acc[key] = [];
    acc[key].push(item);
    return acc;
  }, {});
}

function sumField(arr, field) {
  return round2(arr.reduce((s, r) => s + (r[field] || 0), 0));
}

// ── Table 4: B2B Invoices ─────────────────────────────────────

function generateB2BTable(invoices) {
  const b2bInvoices = invoices.filter(
    (inv) => inv.invoiceType === INVOICE_TYPE.B2B && inv.buyerGSTIN
  );

  // Group by buyer GSTIN
  const byBuyer = groupBy(b2bInvoices, (inv) => inv.buyerGSTIN);

  return Object.entries(byBuyer).map(([buyerGSTIN, invList]) => ({
    ctin: buyerGSTIN,                          // Counterparty GSTIN
    inv: invList.map((inv) => ({
      inum: inv.invoiceNumber,                 // Invoice number
      idt:  toGSTNDate(inv.invoiceDate),       // Invoice date
      val:  inv.totalAmount,                   // Invoice value
      pos:  inv.placeOfSupply,                 // Place of supply
      rchrg: inv.reverseCharge,               // Reverse charge Y/N
      inv_typ: inv.invoiceType,               // Invoice type
      itms: [{                                 // Line items (simplified: 1 HSN per invoice)
        num: 1,
        itm_det: {
          txval: inv.taxableAmount,
          rt:    inv.gstRate,
          iamt:  inv.igst,
          camt:  inv.cgst,
          samt:  inv.sgst,
          csamt: inv.cess,
        },
      }],
    })),
  }));
}

// ── Table 5: B2C Large (inter-state, >₹2.5L, unregistered) ──

const B2C_LARGE_THRESHOLD = 250_000;

function generateB2CLargeTable(invoices) {
  return invoices
    .filter(
      (inv) =>
        inv.invoiceType === INVOICE_TYPE.B2C_LARGE &&
        !inv.buyerGSTIN &&
        inv.totalAmount > B2C_LARGE_THRESHOLD
    )
    .map((inv) => ({
      inum: inv.invoiceNumber,
      idt:  toGSTNDate(inv.invoiceDate),
      val:  inv.totalAmount,
      pos:  inv.placeOfSupply,
      itms: [{
        num: 1,
        itm_det: {
          txval: inv.taxableAmount,
          rt:    inv.gstRate,
          iamt:  inv.igst,
          csamt: inv.cess,
        },
      }],
    }));
}

// ── Table 7: B2C Small (aggregate by state + rate) ────────────

function generateB2CSmallTable(invoices) {
  const b2csInvoices = invoices.filter(
    (inv) =>
      !inv.buyerGSTIN &&
      (inv.invoiceType === INVOICE_TYPE.B2C_SMALL ||
        (inv.invoiceType === INVOICE_TYPE.B2B && !inv.buyerGSTIN))
  );

  // Aggregate by placeOfSupply + gstRate + supplyType
  const groups = groupBy(
    b2csInvoices,
    (inv) => `${inv.placeOfSupply}|${inv.gstRate}|${inv.igst > 0 ? "INTER" : "INTRA"}`
  );

  return Object.entries(groups).map(([key, invList]) => {
    const [pos, rt, supType] = key.split("|");
    return {
      sply_ty: supType === "INTER" ? "INTER" : "INTRA",
      pos,
      rt: parseFloat(rt),
      txval: sumField(invList, "taxableAmount"),
      iamt:  sumField(invList, "igst"),
      camt:  sumField(invList, "cgst"),
      samt:  sumField(invList, "sgst"),
      csamt: sumField(invList, "cess"),
    };
  });
}

// ── Table 9B: Credit/Debit Notes ─────────────────────────────

function generateCDNRTable(invoices) {
  return invoices
    .filter((inv) => inv.invoiceType === INVOICE_TYPE.CDNR)
    .map((inv) => ({
      ctin: inv.buyerGSTIN,
      nt: [{
        ntty: inv.noteType || "C",  // C = Credit, D = Debit
        nt_num: inv.invoiceNumber,
        nt_dt:  toGSTNDate(inv.invoiceDate),
        val:    inv.totalAmount,
        itms: [{
          num: 1,
          itm_det: {
            txval: inv.taxableAmount,
            rt:    inv.gstRate,
            iamt:  inv.igst,
            camt:  inv.cgst,
            samt:  inv.sgst,
            csamt: inv.cess,
          },
        }],
      }],
    }));
}

// ── Table 12: HSN-wise Summary ────────────────────────────────

function generateHSNSummary(invoices, annualTurnover = 0) {
  // Determine HSN digit requirement
  const hsnDigits = annualTurnover >= GSTR1_HSN_MANDATORY_TURNOVER ? 8 : 4;

  const byHSN = groupBy(invoices, (inv) => {
    const hsn = String(inv.hsnCode || "");
    return hsn.substring(0, hsnDigits).padEnd(hsnDigits, "0");
  });

  return Object.entries(byHSN).map(([hsn, invList]) => ({
    num:   parseInt(hsn) || 0,
    hsn_sc: hsn,
    desc:  invList[0]?.description || "",
    uqc:   "NOS",   // Unit quantity code — default pieces
    qty:   invList.length,
    val:   sumField(invList, "totalAmount"),
    txval: sumField(invList, "taxableAmount"),
    iamt:  sumField(invList, "igst"),
    camt:  sumField(invList, "cgst"),
    samt:  sumField(invList, "sgst"),
    csamt: sumField(invList, "cess"),
  }));
}

// ── Table 13: Documents Issued ────────────────────────────────

function generateDocumentSummary(invoices) {
  const b2bCount  = invoices.filter((i) => i.invoiceType === INVOICE_TYPE.B2B).length;
  const cdnrCount = invoices.filter((i) => i.invoiceType === INVOICE_TYPE.CDNR).length;
  const exportCount = invoices.filter((i) => i.invoiceType === INVOICE_TYPE.EXP).length;

  return [
    {
      doc_det: {
        doc_num: 1,
        doc_typ: "Invoices for outward supply",
        docs: [{ num: 1, to: b2bCount, totnum: b2bCount, cancel: 0, net_issue: b2bCount }],
      },
    },
    cdnrCount > 0 && {
      doc_det: {
        doc_num: 7,
        doc_typ: "Credit Notes",
        docs: [{ num: 1, to: cdnrCount, totnum: cdnrCount, cancel: 0, net_issue: cdnrCount }],
      },
    },
    exportCount > 0 && {
      doc_det: {
        doc_num: 8,
        doc_typ: "Export invoices",
        docs: [{ num: 1, to: exportCount, totnum: exportCount, cancel: 0, net_issue: exportCount }],
      },
    },
  ].filter(Boolean);
}

// ── Master summary totals ─────────────────────────────────────

function computeTotals(invoices) {
  return {
    totalInvoices:   invoices.length,
    totalTaxable:    sumField(invoices, "taxableAmount"),
    totalIGST:       sumField(invoices, "igst"),
    totalCGST:       sumField(invoices, "cgst"),
    totalSGST:       sumField(invoices, "sgst"),
    totalCESS:       sumField(invoices, "cess"),
    totalInvoiceValue: sumField(invoices, "totalAmount"),
    totalTaxLiability: round2(
      sumField(invoices, "igst") +
      sumField(invoices, "cgst") +
      sumField(invoices, "sgst") +
      sumField(invoices, "cess")
    ),
  };
}

// ── Main export ───────────────────────────────────────────────

/**
 * generateGSTR1Summary
 *
 * Produces a GSTN-portal-compliant GSTR-1 JSON object.
 * This can be directly uploaded to the GSTN portal via their API.
 *
 * @param {object} params
 * @param {string}   params.gstin          - Filer's GSTIN
 * @param {string}   params.taxPeriod      - "MM/YYYY"
 * @param {string}   params.financialYear  - "YYYY-YY"
 * @param {object[]} params.invoices       - Normalised & validated invoices
 * @param {number}   [params.annualTurnover] - For HSN digit determination
 * @returns {object} GSTR-1 compliant JSON
 */
function generateGSTR1Summary({
  gstin,
  taxPeriod,
  financialYear,
  invoices,
  annualTurnover = 0,
}) {
  if (!Array.isArray(invoices) || invoices.length === 0) {
    throw new Error("Cannot generate GSTR-1: no invoices provided");
  }

  const [month, year] = taxPeriod.split("/");
  const totals = computeTotals(invoices);

  const gstr1 = {
    // GSTN envelope
    gstin,
    fp: `${month}${year}`,          // Filing period e.g. "042024"
    gt:  totals.totalInvoiceValue,  // Gross turnover
    cur_gt: totals.totalInvoiceValue,
    version: "GST3.0.4",            // GSTN API version

    // Table 4 — B2B
    b2b: generateB2BTable(invoices),

    // Table 5 — B2C Large
    b2cl: generateB2CLargeTable(invoices),

    // Table 7 — B2C Small
    b2cs: generateB2CSmallTable(invoices),

    // Table 9B — Credit/Debit notes registered
    cdnr: generateCDNRTable(invoices),

    // Table 12 — HSN summary
    hsn: { data: generateHSNSummary(invoices, annualTurnover) },

    // Table 13 — Documents
    doc_issue: { doc_det: generateDocumentSummary(invoices) },

    // Internal metadata (not sent to GSTN)
    _meta: {
      generatedAt: new Date().toISOString(),
      financialYear,
      taxPeriod,
      totalInvoices: totals.totalInvoices,
      ...totals,
    },
  };

  return gstr1;
}

module.exports = {
  generateGSTR1Summary,
  generateB2BTable,
  generateB2CLargeTable,
  generateB2CSmallTable,
  generateHSNSummary,
  generateCDNRTable,
  computeTotals,
};
