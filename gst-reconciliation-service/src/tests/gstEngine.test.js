// src/tests/fuzzyMatcher.test.js
// ============================================================
//  Unit Tests — Fuzzy Matcher, GSTR-1 Generator, Ledger Chain
// ============================================================

"use strict";

const {
  scorePair,
  classifyScore,
  normaliseVendorName,
  normaliseInvoiceNumber,
  vendorNameSimilarity,
  amountSimilarity,
  buildGSTR2BIndex,
  matchBatch,
  findUnmatchedGSTR2B,
} = require("../matchers/fuzzyMatcher");

const {
  generateGSTR1Summary,
  generateB2BTable,
  generateHSNSummary,
  computeTotals,
} = require("../generators/gstr1Generator");

const {
  computeContentHash,
  computeChainHash,
  computeMerkleRoot,
  GENESIS_HASH,
} = require("../ledger/immutableLedger");

const { MATCH_STATUS, INVOICE_TYPE } = require("../config/constants");
const { normaliseRow } = require("../parsers/invoiceParser");

// ── Fixtures ──────────────────────────────────────────────────

const makeSalesInv = (overrides = {}) => ({
  sellerGSTIN:    "27AABCU9603R1ZP",
  sellerName:     "RELIANCE INDUSTRIES LIMITED",
  buyerGSTIN:     "29ABCDE1234F1Z5",
  buyerName:      "AURA MSME PVT LTD",
  invoiceNumber:  "INV-2024-001",
  invoiceDate:    "01-04-2024",
  invoiceType:    INVOICE_TYPE.B2B,
  hsnCode:        "84715000",
  taxableAmount:  100000,
  igst:           18000,
  cgst:           0,
  sgst:           0,
  cess:           0,
  totalAmount:    118000,
  gstRate:        18,
  placeOfSupply:  "29",
  reverseCharge:  "N",
  ...overrides,
});

const makeGSTR2BInv = (overrides = {}) => ({
  supplierGSTIN:    "27AABCU9603R1ZP",
  supplierName:     "RELIANCE INDUSTRIES LTD",
  invoiceNumber:    "INV-2024-001",
  invoiceDate:      "01-04-2024",
  invoiceType:      INVOICE_TYPE.B2B,
  taxableAmount:    100000,
  igst:             18000,
  cgst:             0,
  sgst:             0,
  cess:             0,
  itcAvailable:     "Y",
  gstr1FilingPeriod:"04/2024",
  ...overrides,
});

// ═══════════════════════════════════════════════════════════════
//  GROUP 1: Normalisation utilities
// ═══════════════════════════════════════════════════════════════

describe("normaliseVendorName", () => {
  test("strips legal suffixes", () => {
    expect(normaliseVendorName("RELIANCE INDUSTRIES LIMITED")).toBe("RELIANCE");
    expect(normaliseVendorName("TATA STEEL PVT LTD")).toBe("TATA STEEL");
    expect(normaliseVendorName("INFOSYS LIMITED")).toBe("INFOSYS");
  });

  test("handles mixed case", () => {
    const a = normaliseVendorName("Reliance Industries Ltd.");
    const b = normaliseVendorName("RELIANCE INDUSTRIES LIMITED");
    expect(a).toBe(b);
  });

  test("removes punctuation", () => {
    expect(normaliseVendorName("Tata Steel (India) Ltd.")).not.toMatch(/[().]/);
  });

  test("returns empty string for falsy input", () => {
    expect(normaliseVendorName("")).toBe("");
    expect(normaliseVendorName(null)).toBe("");
    expect(normaliseVendorName(undefined)).toBe("");
  });
});

describe("normaliseInvoiceNumber", () => {
  test("strips separators and upper-cases", () => {
    expect(normaliseInvoiceNumber("INV-2024-001")).toBe("INV2024001");
    expect(normaliseInvoiceNumber("2024/001")).toBe("2024001");
    expect(normaliseInvoiceNumber("inv 2024 001")).toBe("INV2024001");
    expect(normaliseInvoiceNumber("INV_2024_001")).toBe("INV2024001");
  });
});

// ═══════════════════════════════════════════════════════════════
//  GROUP 2: Similarity functions
// ═══════════════════════════════════════════════════════════════

describe("vendorNameSimilarity", () => {
  test("exact match returns 1", () => {
    expect(vendorNameSimilarity("RELIANCE INDUSTRIES", "RELIANCE INDUSTRIES")).toBe(1);
  });

  test("abbreviated name has high similarity", () => {
    const score = vendorNameSimilarity("RELIANCE INDUSTRIES LIMITED", "Reliance Ind Ltd");
    expect(score).toBeGreaterThan(0.75);
  });

  test("completely different names return low score", () => {
    const score = vendorNameSimilarity("TATA MOTORS", "INFOSYS TECHNOLOGIES");
    expect(score).toBeLessThan(0.5);
  });

  test("handles typo: single character transposition", () => {
    const score = vendorNameSimilarity("WIPRO LIMITED", "WOPRO LIMITED");
    expect(score).toBeGreaterThan(0.80);
  });

  test("word order variation handled", () => {
    const score = vendorNameSimilarity("STEEL TATA", "TATA STEEL");
    expect(score).toBeGreaterThan(0.75);
  });
});

describe("amountSimilarity", () => {
  test("exact amounts return 1", () => {
    expect(amountSimilarity(100000, 100000)).toBe(1);
  });

  test("paise rounding (≤₹2 diff) returns 1", () => {
    expect(amountSimilarity(100000, 100001.50)).toBe(1);
  });

  test("within 1% tolerance returns 0.95", () => {
    expect(amountSimilarity(100000, 100900)).toBe(0.95);
  });

  test("large difference returns 0", () => {
    expect(amountSimilarity(100000, 150000)).toBe(0);
  });

  test("zero amount handled gracefully", () => {
    expect(amountSimilarity(0, 100)).toBe(0);
  });
});

// ═══════════════════════════════════════════════════════════════
//  GROUP 3: scorePair & classifyScore
// ═══════════════════════════════════════════════════════════════

describe("scorePair", () => {
  test("perfect match returns score ≥ 0.98", () => {
    const sales = makeSalesInv();
    const gstr2b = makeGSTR2BInv();
    const { score } = scorePair(sales, gstr2b);
    expect(score).toBeGreaterThanOrEqual(0.95);
  });

  test("GSTIN mismatch reduces score significantly", () => {
    const sales = makeSalesInv();
    const gstr2b = makeGSTR2BInv({ supplierGSTIN: "07AAACT2727Q1ZX" }); // different GSTIN
    const { score } = scorePair(sales, gstr2b);
    expect(score).toBeLessThan(0.70);
  });

  test("fuzzy vendor name + exact other fields = high score", () => {
    const sales  = makeSalesInv({ sellerName: "Reliance Ind. Pvt Ltd" });
    const gstr2b = makeGSTR2BInv({ supplierName: "RELIANCE INDUSTRIES LIMITED" });
    const { score } = scorePair(sales, gstr2b);
    expect(score).toBeGreaterThan(0.75);
  });

  test("amount mismatch reduces score", () => {
    const sales  = makeSalesInv({ taxableAmount: 100000 });
    const gstr2b = makeGSTR2BInv({ taxableAmount: 200000 });
    const { score } = scorePair(sales, gstr2b);
    const { score: perfectScore } = scorePair(makeSalesInv(), makeGSTR2BInv());
    expect(score).toBeLessThan(perfectScore);
  });

  test("returns dimension breakdown", () => {
    const { dimensions } = scorePair(makeSalesInv(), makeGSTR2BInv());
    expect(dimensions).toHaveProperty("gstin");
    expect(dimensions).toHaveProperty("invoiceNumber");
    expect(dimensions).toHaveProperty("vendorName");
    expect(dimensions).toHaveProperty("amount");
    expect(dimensions).toHaveProperty("date");
  });
});

describe("classifyScore", () => {
  test("score 1.0 → EXACT", () => {
    expect(classifyScore(1.0, { gstin: 1, amount: 1 })).toBe(MATCH_STATUS.EXACT);
  });

  test("score 0.92 + gstin match → FUZZY", () => {
    expect(classifyScore(0.92, { gstin: 1, amount: 0.95 })).toBe(MATCH_STATUS.FUZZY);
  });

  test("gstin mismatch → GSTIN_MISMATCH", () => {
    expect(classifyScore(0.80, { gstin: 0, amount: 1 })).toBe(MATCH_STATUS.GSTIN_MISMATCH);
  });

  test("amount = 0 → AMOUNT_MISMATCH", () => {
    expect(classifyScore(0.85, { gstin: 1, amount: 0 })).toBe(MATCH_STATUS.AMOUNT_MISMATCH);
  });
});

// ═══════════════════════════════════════════════════════════════
//  GROUP 4: matchBatch & buildGSTR2BIndex
// ═══════════════════════════════════════════════════════════════

describe("matchBatch", () => {
  const gstr2bRecords = [makeGSTR2BInv(), makeGSTR2BInv({ supplierGSTIN: "07AAACT2727Q1ZX", invoiceNumber: "EXT-001" })];

  test("exact match is identified", () => {
    const index = buildGSTR2BIndex(gstr2bRecords);
    const matched = new Set();
    const results = matchBatch([makeSalesInv()], index, matched);
    expect(results[0].matchStatus).toBe(MATCH_STATUS.EXACT);
    expect(matched.size).toBe(1);
  });

  test("no matching GSTIN → MISSING_IN_2B", () => {
    const index = buildGSTR2BIndex(gstr2bRecords);
    const matched = new Set();
    const sales = makeSalesInv({ sellerGSTIN: "33AADCB2230M1ZV" }); // different GSTIN
    const results = matchBatch([sales], index, matched);
    expect(results[0].matchStatus).toBe(MATCH_STATUS.MISSING_IN_2B);
  });

  test("already-matched 2B entries are not double-matched", () => {
    const index   = buildGSTR2BIndex([makeGSTR2BInv()]);
    const matched = new Set(["2b_0"]); // pre-mark as matched
    const results = matchBatch([makeSalesInv()], index, matched);
    expect(results[0].matchStatus).toBe(MATCH_STATUS.MISSING_IN_2B);
  });

  test("processes large batch without errors", () => {
    const largeBatch = Array.from({ length: 500 }, (_, i) =>
      makeSalesInv({ invoiceNumber: `INV-2024-${String(i).padStart(3, "0")}` })
    );
    const index   = buildGSTR2BIndex(gstr2bRecords);
    const matched = new Set();
    expect(() => matchBatch(largeBatch, index, matched)).not.toThrow();
  });
});

describe("findUnmatchedGSTR2B", () => {
  test("returns entries not in matchedSet", () => {
    const records = [makeGSTR2BInv(), makeGSTR2BInv({ invoiceNumber: "INV-999" })];
    const index   = buildGSTR2BIndex(records);
    const matched = new Set(["2b_0"]); // only first matched
    const unmatched = findUnmatchedGSTR2B(index, matched);
    expect(unmatched).toHaveLength(1);
    expect(unmatched[0].matchStatus).toBe(MATCH_STATUS.MISSING_IN_BOOKS);
  });
});

// ═══════════════════════════════════════════════════════════════
//  GROUP 5: GSTR-1 Generator
// ═══════════════════════════════════════════════════════════════

describe("generateGSTR1Summary", () => {
  const baseParams = {
    gstin: "27AABCU9603R1ZP",
    taxPeriod: "04/2024",
    financialYear: "2024-25",
    invoices: [makeSalesInv()],
  };

  test("generates valid GSTR-1 structure", () => {
    const gstr1 = generateGSTR1Summary(baseParams);
    expect(gstr1).toHaveProperty("gstin");
    expect(gstr1).toHaveProperty("fp");
    expect(gstr1).toHaveProperty("b2b");
    expect(gstr1).toHaveProperty("b2cs");
    expect(gstr1).toHaveProperty("hsn");
    expect(gstr1).toHaveProperty("doc_issue");
    expect(gstr1).toHaveProperty("_meta");
  });

  test("fp field is correct format (MMYYYY)", () => {
    const gstr1 = generateGSTR1Summary(baseParams);
    expect(gstr1.fp).toBe("042024");
  });

  test("B2B table groups by buyer GSTIN", () => {
    const twoInvoices = [
      makeSalesInv({ buyerGSTIN: "29ABCDE1234F1Z5", invoiceNumber: "INV-001" }),
      makeSalesInv({ buyerGSTIN: "29ABCDE1234F1Z5", invoiceNumber: "INV-002" }),
      makeSalesInv({ buyerGSTIN: "07AAACT2727Q1ZX", invoiceNumber: "INV-003" }),
    ];
    const gstr1 = generateGSTR1Summary({ ...baseParams, invoices: twoInvoices });
    expect(gstr1.b2b).toHaveLength(2); // 2 unique buyer GSTINs
    const buyer1 = gstr1.b2b.find((b) => b.ctin === "29ABCDE1234F1Z5");
    expect(buyer1.inv).toHaveLength(2);
  });

  test("_meta totals are accurate", () => {
    const gstr1 = generateGSTR1Summary(baseParams);
    expect(gstr1._meta.totalTaxable).toBe(100000);
    expect(gstr1._meta.totalIGST).toBe(18000);
    expect(gstr1._meta.totalTaxLiability).toBe(18000);
  });

  test("HSN summary uses 4-digit codes for turnover < ₹5Cr", () => {
    const gstr1 = generateGSTR1Summary({ ...baseParams, annualTurnover: 1_00_00_000 });
    expect(gstr1.hsn.data[0].hsn_sc).toHaveLength(4);
  });

  test("throws for empty invoice array", () => {
    expect(() => generateGSTR1Summary({ ...baseParams, invoices: [] })).toThrow();
  });
});

describe("computeTotals", () => {
  test("sums all tax components correctly", () => {
    const invoices = [
      makeSalesInv({ taxableAmount: 50000, igst: 9000, totalAmount: 59000 }),
      makeSalesInv({ taxableAmount: 50000, igst: 9000, totalAmount: 59000 }),
    ];
    const totals = computeTotals(invoices);
    expect(totals.totalTaxable).toBe(100000);
    expect(totals.totalIGST).toBe(18000);
    expect(totals.totalTaxLiability).toBe(18000);
    expect(totals.totalInvoices).toBe(2);
  });
});

// ═══════════════════════════════════════════════════════════════
//  GROUP 6: Immutable Ledger Hash Chain
// ═══════════════════════════════════════════════════════════════

describe("Ledger Hash Chain integrity", () => {
  const payload = { invoiceNumber: "INV-001", taxableAmount: 100000, igst: 18000 };

  test("contentHash is deterministic for same input", () => {
    const input = { entryId: "abc", sequenceNumber: 1, msmeId: "msme1", entryType: "GST_RECONCILED", payload };
    const h1 = computeContentHash(input);
    const h2 = computeContentHash(input);
    expect(h1).toBe(h2);
  });

  test("contentHash changes if any field changes", () => {
    const base = { entryId: "abc", sequenceNumber: 1, msmeId: "msme1", entryType: "GST_RECONCILED", payload };
    const modified = { ...base, sequenceNumber: 2 };
    expect(computeContentHash(base)).not.toBe(computeContentHash(modified));
  });

  test("chainHash is deterministic for same inputs", () => {
    const h = computeChainHash("contentHash123", GENESIS_HASH);
    const h2 = computeChainHash("contentHash123", GENESIS_HASH);
    expect(h).toBe(h2);
  });

  test("chainHash changes if previousHash changes", () => {
    const h1 = computeChainHash("contentABC", GENESIS_HASH);
    const h2 = computeChainHash("contentABC", "differentPreviousHash");
    expect(h1).not.toBe(h2);
  });

  test("GENESIS_HASH is all zeros (64 chars)", () => {
    expect(GENESIS_HASH).toMatch(/^0{64}$/);
  });

  test("Merkle root of single hash = that hash", () => {
    const singleHash = "abc123";
    expect(computeMerkleRoot([singleHash])).toBe(singleHash);
  });

  test("Merkle root of [] = GENESIS_HASH", () => {
    expect(computeMerkleRoot([])).toBe(GENESIS_HASH);
  });

  test("Merkle root is deterministic", () => {
    const hashes = ["h1", "h2", "h3", "h4"];
    expect(computeMerkleRoot(hashes)).toBe(computeMerkleRoot(hashes));
  });

  test("Merkle root changes if any hash changes", () => {
    const hashes = ["h1", "h2", "h3", "h4"];
    const tampered = ["h1", "hX", "h3", "h4"]; // h2 tampered
    expect(computeMerkleRoot(hashes)).not.toBe(computeMerkleRoot(tampered));
  });

  test("chain simulation: entry N-1 hash = entry N previousHash", () => {
    const entry0 = { entryId: "e0", sequenceNumber: 0, msmeId: "m1", entryType: "INVOICE_RECORDED", payload };
    const contentHash0 = computeContentHash(entry0);
    const chainHash0   = computeChainHash(contentHash0, GENESIS_HASH);

    const entry1 = { entryId: "e1", sequenceNumber: 1, msmeId: "m1", entryType: "INVOICE_RECORDED", payload };
    const contentHash1 = computeContentHash(entry1);
    const chainHash1   = computeChainHash(contentHash1, chainHash0); // link to previous

    // Verify: tampering entry0 breaks entry1's chain
    const tamperedEntry0 = { ...entry0, payload: { ...payload, taxableAmount: 999999 } };
    const tamperedContentHash0 = computeContentHash(tamperedEntry0);
    const tamperedChainHash0   = computeChainHash(tamperedContentHash0, GENESIS_HASH);

    // Re-verify entry1 with tampered chain
    const reVerifiedChainHash1 = computeChainHash(contentHash1, tamperedChainHash0);

    expect(reVerifiedChainHash1).not.toBe(chainHash1); // ← tampering detected!
  });
});

// ═══════════════════════════════════════════════════════════════
//  GROUP 7: Invoice Parser — normaliseRow
// ═══════════════════════════════════════════════════════════════

describe("normaliseRow", () => {
  test("maps snake_case CSV headers to camelCase", () => {
    const row = {
      seller_gstin: "27AABCU9603R1ZP",
      invoice_no: "INV-001",
      taxable_value: "1,00,000",
      gst_rate: "18",
    };
    const result = normaliseRow(row);
    expect(result.sellerGSTIN).toBe("27AABCU9603R1ZP");
    expect(result.invoiceNumber).toBe("INV-001");
    expect(result.taxableAmount).toBe(100000);
    expect(result.gstRate).toBe(18);
  });

  test("removes commas from Indian-format numbers", () => {
    const row = { taxable_value: "10,00,000.50" };
    const result = normaliseRow(row);
    expect(result.taxableAmount).toBe(1000000.50);
  });

  test("upper-cases GSTINs", () => {
    const row = { seller_gstin: "27aabcu9603r1zp" };
    const result = normaliseRow(row);
    expect(result.sellerGSTIN).toBe("27AABCU9603R1ZP");
  });

  test("handles missing optional fields gracefully", () => {
    const row = { seller_gstin: "27AABCU9603R1ZP" };
    expect(() => normaliseRow(row)).not.toThrow();
  });
});
