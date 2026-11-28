const { SalesInvoiceSchema, SalesUploadSchema, GSTR2BInvoiceSchema, GSTR2BUploadSchema } = require("../validators/invoiceSchema");
test.each(["31-02-2024", "29-02-2023", "31-04-2024", "00-01-2024", "01-13-2024"])("rejects impossible date %s", value => {
  for (const schema of [SalesInvoiceSchema, GSTR2BInvoiceSchema]) expect(schema.shape.invoiceDate.safeParse(value).success).toBe(false);
});
test.each(["29-02-2024", "28-02-2023", "31-12-2024"])("accepts real date %s", value => {
  expect(SalesInvoiceSchema.shape.invoiceDate.safeParse(value).success).toBe(true);
});
test.each(["00/2024", "13/2024", "1/2024"])("rejects invalid period %s", value => {
  for (const schema of [SalesUploadSchema, GSTR2BUploadSchema]) expect(schema.shape.taxPeriod.safeParse(value).success).toBe(false);
});
test.each(["01/2024", "12/2024"])("accepts valid period %s", value => {
  for (const schema of [SalesUploadSchema, GSTR2BUploadSchema]) expect(schema.shape.taxPeriod.safeParse(value).success).toBe(true);
});
