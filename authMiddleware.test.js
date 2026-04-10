// tests/authMiddleware.test.js
"use strict";

const { detectAnomalyType, isImpossibleTravel, verifyToken, signToken } = require("../src/middleware/authMiddleware");

describe("Anomaly Detection", () => {
  const base = { city:"Mumbai", country:"IN", timestamp: Date.now() - 5*60*1000, geo:{ lat:19.07, lon:72.87 } };

  test("null prev session → no anomaly", () => { expect(detectAnomalyType(null, base)).toBeNull(); });
  test("same city within 10 min → no anomaly", () => {
    const same = { ...base, timestamp: Date.now() };
    expect(detectAnomalyType(base, same)).toBeNull();
  });
  test("different city within 10 min → city_change", () => {
    const diff = { ...base, city:"Delhi", timestamp: Date.now() };
    expect(detectAnomalyType(base, diff)).toBe("city_change");
  });
  test("different country → country_change", () => {
    const abroad = { ...base, country:"US", city:"New York", timestamp: Date.now() };
    expect(detectAnomalyType(base, abroad)).toBe("country_change");
  });
  test("impossible travel (Mumbai → London in 2min) → impossible_travel", () => {
    const recent = { city:"Mumbai", country:"IN", timestamp: Date.now() - 2*60*1000, geo:{ lat:19.07, lon:72.87 } };
    const london = { city:"London", country:"GB", timestamp: Date.now(), geo:{ lat:51.50, lon:-0.12 } };
    expect(detectAnomalyType(recent, london)).toBe("impossible_travel");
  });
  test("same city after 15 minutes → no anomaly (window expired)", () => {
    const old = { ...base, timestamp: Date.now() - 16*60*1000 };
    const diff = { ...base, city:"Delhi", timestamp: Date.now() };
    // 16 min > 10 min window → should NOT trigger city_change
    expect(detectAnomalyType(old, diff)).toBeNull();
  });
});

describe("Haversine / Impossible Travel", () => {
  test("Mumbai to Delhi ~1,150km — slow travel → not impossible", () => {
    const prev = { timestamp: Date.now() - 4*3600*1000, geo:{ lat:19.07, lon:72.87 } }; // 4hrs ago
    const curr = { lat:28.63, lon:77.21 };
    expect(isImpossibleTravel(prev, curr)).toBe(false);
  });
  test("Mumbai to New York in 10 min → impossible", () => {
    const prev = { timestamp: Date.now() - 10*60*1000, geo:{ lat:19.07, lon:72.87 } };
    const curr = { lat:40.71, lon:-74.00 };
    expect(isImpossibleTravel(prev, curr)).toBe(true);
  });
});

describe("JWT utilities", () => {
  test("signToken + verifyToken round-trip", () => {
    const payload = { msme_id:"MSME-001", gstin:"27AABCU9603R1ZP" };
    const token = signToken(payload, "1m");
    const decoded = verifyToken(token);
    expect(decoded.msme_id).toBe("MSME-001");
    expect(decoded.gstin).toBe("27AABCU9603R1ZP");
  });
  test("expired token throws", () => {
    const token = signToken({ id:"x" }, "-1s");
    expect(() => verifyToken(token)).toThrow();
  });
});
