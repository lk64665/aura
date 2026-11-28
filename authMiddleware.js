// middleware/authMiddleware.js
// ============================================================
//  Aura — JWT Auth + Anomaly Detection Middleware
//
//  Anomaly rules:
//   1. Different city within 10 minutes → OTP required
//   2. Country change in any time window → OTP required
//   3. Impossible travel (>900km/hr by straight line) → block
//   4. >5 failed OTP attempts → lockout 30 min
// ============================================================
"use strict";

const jwt    = require("jsonwebtoken");
const crypto = require("crypto");

const SECRET = process.env.JWT_SECRET || "change-me-in-production";
const ANOMALY_WINDOW_MS   = 10 * 60 * 1000;  // 10 minutes
const MAX_OTP_ATTEMPTS    = 5;
const OTP_LOCKOUT_MS      = 30 * 60 * 1000;  // 30 minutes
const OTP_TTL_MS          = 5 * 60 * 1000;   // 5 minutes

// In-memory stores (use Redis in production)
const sessions = new Map();  // token → session data
const otpStore  = new Map();  // userId → { otp, attempts, expiry, lockedUntil }

// ── Geo helpers ───────────────────────────────────────────────
function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const dLat = (lat2 - lat1) * Math.PI / 180;
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const a = Math.sin(dLat/2)**2 + Math.cos(lat1*Math.PI/180) * Math.cos(lat2*Math.PI/180) * Math.sin(dLon/2)**2;
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a));
}

function isImpossibleTravel(prevSession, newGeo) {
  const validGeo = (geo) =>
    geo != null && Number.isFinite(geo.lat) && Number.isFinite(geo.lon) &&
    Math.abs(geo.lat) <= 90 && Math.abs(geo.lon) <= 180;
  if (!validGeo(prevSession?.geo) || !validGeo(newGeo)) return false;
  const distKm  = haversineKm(prevSession.geo.lat, prevSession.geo.lon, newGeo.lat, newGeo.lon);
  const timeDiffHr = (Date.now() - prevSession.timestamp) / 3600000;
  return timeDiffHr > 0 && (distKm / timeDiffHr) > 900;
}

function detectAnomalyType(prevSession, newSession) {
  if (!prevSession) return null;

  // Impossible travel check (>900 km/hr)
  if (isImpossibleTravel(prevSession, newSession.geo)) return "impossible_travel";

  const timeDiff = newSession.timestamp - prevSession.timestamp;

  // Country change at any time
  if (prevSession.country !== newSession.country) return "country_change";

  // City change within 10 minutes
  if (prevSession.city !== newSession.city && timeDiff < ANOMALY_WINDOW_MS) return "city_change";

  return null;
}

// ── OTP generator ─────────────────────────────────────────────
function generateOTP() {
  return crypto.randomInt(100000, 999999).toString();
}

function sendOTPViaSMS(phone, otp) {
  // In production: call SMS gateway (Twilio, AWS SNS, MSG91)
  console.log(`[OTP] Send to ${phone}: ${otp}`);
}

// ── JWT utilities ─────────────────────────────────────────────
function signToken(payload, expiresIn = "1h") {
  return jwt.sign(payload, SECRET, { algorithm: "HS256", expiresIn });
}

function verifyToken(token) {
  return jwt.verify(token, SECRET, { algorithms: ["HS256"] });
}

// ── Core auth middleware ───────────────────────────────────────
function authenticate(req, res, next) {
  const authHeader = req.headers.authorization;
  if (!authHeader?.startsWith("Bearer ")) {
    return res.status(401).json({ error: "Missing or malformed Authorization header" });
  }

  const token = authHeader.slice(7);
  try {
    const payload = verifyToken(token);
    req.user      = payload;
    req.token     = token;
    next();
  } catch (err) {
    if (err.name === "TokenExpiredError") return res.status(401).json({ error: "Token expired", code: "TOKEN_EXPIRED" });
    return res.status(401).json({ error: "Invalid token", code: "INVALID_TOKEN" });
  }
}

// ── Anomaly detection middleware ──────────────────────────────
function anomalyDetection(req, res, next) {
  const userId = req.user?.msme_id;
  if (!userId) return next();

  // Extract request geo context (from IP geolocation header, or mock)
  const newSession = {
    city:      req.headers["x-geo-city"]    || req.body?.city    || "Unknown",
    country:   req.headers["x-geo-country"] || req.body?.country || "IN",
    ip:        req.ip,
    timestamp: Date.now(),
    geo: {
      lat: parseFloat(req.headers["x-geo-lat"] || "0"),
      lon: parseFloat(req.headers["x-geo-lon"] || "0"),
    }
  };

  const prevSession = sessions.get(userId);
  const anomalyType = detectAnomalyType(prevSession, newSession);

  if (anomalyType === "impossible_travel") {
    console.warn(`[SECURITY] Impossible travel for ${userId}: blocked`);
    return res.status(403).json({
      error: "Access blocked", code: "IMPOSSIBLE_TRAVEL",
      message: "Login blocked: impossible travel velocity detected. Contact support.",
    });
  }

  if (anomalyType) {
    const otp  = generateOTP();
    const expiry = Date.now() + OTP_TTL_MS;

    otpStore.set(userId, { otp, attempts: 0, expiry, lockedUntil: 0, anomalyType, newSession });
    sendOTPViaSMS(req.user.phone || "XXXXXXXXXX", otp);

    return res.status(202).json({
      code:         "OTP_REQUIRED",
      anomaly_type: anomalyType,
      message:      `Security verification required: login from ${anomalyType === "city_change" ? `new city (${newSession.city})` : anomalyType === "country_change" ? `different country (${newSession.country})` : "suspicious location"}.`,
      otp_sent_to:  req.user.phone ? `****${req.user.phone.slice(-4)}` : "registered mobile",
      expires_in:   OTP_TTL_MS / 1000,
    });
  }

  // No anomaly: update session and proceed
  sessions.set(userId, newSession);
  next();
}

// ── OTP verify endpoint handler ───────────────────────────────
function verifyOTPHandler(req, res) {
  const { otp, msme_id } = req.body;
  if (!otp || !msme_id) return res.status(400).json({ error: "otp and msme_id required" });

  const record = otpStore.get(msme_id);
  if (!record) return res.status(400).json({ error: "No pending OTP verification" });

  // Lockout check
  if (record.lockedUntil > Date.now()) {
    return res.status(429).json({
      error: "Account temporarily locked due to too many failed attempts",
      locked_until: new Date(record.lockedUntil).toISOString(),
    });
  }

  // Expiry check
  if (Date.now() > record.expiry) {
    otpStore.delete(msme_id);
    return res.status(400).json({ error: "OTP expired. Please login again." });
  }

  // Attempt check
  if (record.attempts >= MAX_OTP_ATTEMPTS) {
    record.lockedUntil = Date.now() + OTP_LOCKOUT_MS;
    return res.status(429).json({ error: "Too many failed attempts. Account locked for 30 minutes." });
  }

  if (otp !== record.otp) {
    record.attempts++;
    otpStore.set(msme_id, record);
    return res.status(400).json({
      error: "Invalid OTP",
      attempts_remaining: MAX_OTP_ATTEMPTS - record.attempts,
    });
  }

  // ✓ OTP verified — update session and issue refreshed token
  sessions.set(msme_id, record.newSession);
  otpStore.delete(msme_id);

  // Issue a new token with a "verified" flag
  const existingPayload = jwt.decode(req.headers.authorization?.slice(7) || "") || { msme_id };
  const newToken = signToken({ ...existingPayload, anomaly_verified: true, anomaly_type: record.anomalyType });

  return res.json({
    success: true,
    message: "Identity verified successfully",
    token:   newToken,
    anomaly_cleared: record.anomalyType,
  });
}

module.exports = { authenticate, anomalyDetection, verifyOTPHandler, signToken, verifyToken, detectAnomalyType, isImpossibleTravel };
