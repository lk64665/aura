const { parseCSVStream } = require("../parsers/invoiceParser");
test("awaits sequential CSV batches and flushes the final partial batch", async () => {
  const csv = "invoice_no\n" + Array.from({length:1001}, (_,i) => "INV-" + i).join("\n");
  const batches = [];
  let active = 0;
  const result = await parseCSVStream(Buffer.from(csv), {onBatch: async batch => {
    expect(active++).toBe(0);
    await new Promise(resolve => setImmediate(resolve));
    batches.push(batch);
    active--;
  }});
  expect(batches.map(batch => batch.length)).toEqual([500,500,1]);
  expect(batches[2][0].invoiceNumber).toBe("INV-1000");
  expect(result.totalRows).toBe(1001);
  expect(result.parseErrors).toEqual([]);
});
test("passes callback errors to onError and continues", async () => {
  const error = new Error("batch failed");
  const onError = jest.fn();
  await parseCSVStream(Buffer.from("invoice_no\nINV-1"), {onBatch: async () => {throw error}, onError});
  expect(onError).toHaveBeenCalledWith(error);
});

test("begins processing before the entire CSV source is drained", async () => {
  const { Readable } = require("stream");
  let drained = false;
  const source = Readable.from((async function* () {
    yield "invoice_no\n";
    for (let i=0; i<40; i++) yield Array.from({length:500}, (_,j) => "INV-" + (i*500+j)).join("\n") + "\n";
    drained = true;
  })());
  let first = true;
  await parseCSVStream(source, {onBatch: async () => {
    if (first) { expect(drained).toBe(false); first = false; }
    await new Promise(resolve => setImmediate(resolve));
  }});
  expect(drained).toBe(true);
});
