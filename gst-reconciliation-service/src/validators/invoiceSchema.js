// src/validators/invoiceSchema.js
// ============================================================
//  Aura — Invoice Validation Schemas (Zod)
//  Validates both inbound sales data and GSTR-2B payloads
// ============================================================

"use strict";

const { z } = require("zod");
const { INVOICE_TYPE, VALID_GST_RATES } = require("../config/constants");

// ── Shared field validators ───────────────────────────────────

const GSTINSchema = z
  .string()
  .length(15, "GSTIN must be exactly 15 characters")
  .regex(
    /^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$/,
    "Invalid GSTIN format"
  );

const HSNSchema = z
  .string()
  .regex(/^\d{4,8}$/, "HSN/SAC must be 4–8 digits");

const InvoiceDateSchema = z
  .string()
  .regex(/^\d{2}-\d{2}-\d{4}$/, "Date must be DD-MM-YYYY")
  .refine((d) => {
    const [day, month, year] = d.split("-").map(Number);
    const dt = new Date(year, month - 1, day);
    return dt.getFullYear() === year && dt.getMonth() === month - 1 && dt.getDate() === day;
  }, "Invalid date");

const GSTRateSchema = z
  .number()
  .refine((r) => VALID_GST_RATES.has(r), {
    message: `GST rate must be one of: ${[...VALID_GST_RATES].join(", ")}`,
  });

const PositiveAmountSchema = z
  .number()
  .positive("Amount must be positive")
  .multipleOf(0.01, "Amount cannot have more than 2 decimal places");

// ── Sales Invoice (uploaded by MSME) ─────────────────────────

const SalesInvoiceSchema = z.object({
  // Seller info
  sellerGSTIN: GSTINSchema,
  sellerName: z.string().min(1).max(100),

  // Buyer info
  buyerGSTIN: GSTINSchema.optional(),
  buyerName: z.string().min(1).max(100),

  // Invoice details
  invoiceNumber: z
    .string()
    .min(1)
    .max(16, "Invoice number max 16 chars per GSTN")
    .regex(/^[A-Z0-9\-\/]+$/i, "Invalid invoice number chars"),
  invoiceDate: InvoiceDateSchema,
  invoiceType: z.nativeEnum(INVOICE_TYPE).default(INVOICE_TYPE.B2B),

  // HSN
  hsnCode: HSNSchema,
  description: z.string().max(255).optional(),

  // Amounts (all in INR)
  taxableAmount: PositiveAmountSchema,
  igst: z.number().min(0).multipleOf(0.01).default(0),
  cgst: z.number().min(0).multipleOf(0.01).default(0),
  sgst: z.number().min(0).multipleOf(0.01).default(0),
  cess: z.number().min(0).multipleOf(0.01).default(0),
  totalAmount: PositiveAmountSchema,

  // GST rate
  gstRate: GSTRateSchema,

  // Place of supply (2-digit state code)
  placeOfSupply: z
    .string()
    .regex(/^\d{2}$/, "Place of supply must be 2-digit state code"),

  // Reverse charge
  reverseCharge: z.enum(["Y", "N"]).default("N"),
});

// ── GSTR-2B Invoice (from GSTN portal) ───────────────────────

const GSTR2BInvoiceSchema = z.object({
  supplierGSTIN: GSTINSchema,
  supplierName: z.string().min(1).max(100),
  invoiceNumber: z.string().min(1).max(16),
  invoiceDate: InvoiceDateSchema,
  invoiceType: z.nativeEnum(INVOICE_TYPE),
  taxableAmount: PositiveAmountSchema,
  igst: z.number().min(0).multipleOf(0.01),
  cgst: z.number().min(0).multipleOf(0.01),
  sgst: z.number().min(0).multipleOf(0.01),
  cess: z.number().min(0).multipleOf(0.01).default(0),
  itcAvailable: z.enum(["Y", "N"]).default("Y"),
  gstr1FilingPeriod: z
    .string()
    .regex(/^(0[1-9]|1[0-2])\/\d{4}$/, "Period must be MM/YYYY"),
  gstn2bGeneratedDate: InvoiceDateSchema.optional(),
});

// ── Batch upload wrapper ──────────────────────────────────────

const SalesUploadSchema = z.object({
  msmeId: z.string().min(1),
  financialYear: z
    .string()
    .regex(/^\d{4}-\d{2}$/, "Financial year must be YYYY-YY, e.g. 2024-25"),
  taxPeriod: z
    .string()
    .regex(/^(0[1-9]|1[0-2])\/\d{4}$/, "Tax period must be MM/YYYY"),
  invoices: z
    .array(SalesInvoiceSchema)
    .min(1, "At least 1 invoice required")
    .max(50_000, "Maximum 50,000 invoices per batch"),
});

const GSTR2BUploadSchema = z.object({
  msmeId: z.string().min(1),
  taxPeriod: z.string().regex(/^(0[1-9]|1[0-2])\/\d{4}$/),
  invoices: z
    .array(GSTR2BInvoiceSchema)
    .min(1)
    .max(100_000),
});

// ── Validation helpers ────────────────────────────────────────

/**
 * Validate and strip unknown fields, returns { data, errors }
 */
function validateSalesInvoices(raw) {
  const result = SalesUploadSchema.safeParse(raw);
  if (!result.success) {
    return { data: null, errors: result.error.flatten() };
  }
  return { data: result.data, errors: null };
}

function validateGSTR2B(raw) {
  const result = GSTR2BUploadSchema.safeParse(raw);
  if (!result.success) {
    return { data: null, errors: result.error.flatten() };
  }
  return { data: result.data, errors: null };
}

module.exports = {
  SalesInvoiceSchema,
  GSTR2BInvoiceSchema,
  SalesUploadSchema,
  GSTR2BUploadSchema,
  GSTINSchema,
  validateSalesInvoices,
  validateGSTR2B,
};
