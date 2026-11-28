const { scorePair, matchBatch } = require("../matchers/fuzzyMatcher");
test.each([[undefined, undefined], ["", ""], ["---", "/"]])("missing invoice numbers do not match: %p %p", (a,b) => {
  const {dimensions} = scorePair({invoiceNumber:a}, {invoiceNumber:b});
  expect(dimensions.invoiceNumber).toBe(0);
});
test("an absent candidate has zero percentage and no match", () => {
  const [result] = matchBatch([{sellerGSTIN:"NOT-FOUND"}], new Map(), new Set());
  expect(result.matchScore).toBe(0);
  expect(result.gstr2bMatch).toBeNull();
  expect(result.matchStatus).toBe("MISSING_IN_2B");
});
