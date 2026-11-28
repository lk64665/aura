const { normaliseRow, parseJSONInvoices } = require("../parsers/invoiceParser");
test("normalizes spaced and canonical headers", () => {
  expect(normaliseRow({"Invoice Number": " INV-1 ", "Taxable Amount": "1,000.50", "totalAmount": "1180.59", "HSN Code": "1234"})).toEqual({invoiceNumber:"INV-1", taxableAmount:1000.5, totalAmount:1180.59, hsnCode:"1234"});
});
test.each([null, [], 42, "invoice"])("rejects non-object row %p", value => expect(() => normaliseRow(value)).toThrow());
test.each(["123oops", "Infinity", "oops"])("rejects invalid amount %s", value => expect(() => normaliseRow({igst:value})).toThrow());
test("retains zero and comma-formatted amounts", () => expect(normaliseRow({igst:"0", taxable_value:"1,00,000.50"})).toMatchObject({igst:0, taxableAmount:100000.5}));
test("reports invalid JSON rows with row numbers", async () => {
  const onBatch = jest.fn();
  const result = await parseJSONInvoices(JSON.stringify([null, {invoice_no:"INV-1"}]), {onBatch});
  expect(result.totalRows).toBe(2);
  expect(result.parseErrors[0].row).toBe(1);
  expect(onBatch).toHaveBeenCalledWith([{invoiceNumber:"INV-1"}]);
});
