// src/index.js
// ============================================================
//  Aura — GST Reconciliation Service
// ============================================================

"use strict";

const express    = require("express");
const helmet     = require("helmet");
const pinoHttp   = require("pino-http");
const mongoose   = require("mongoose");
const reconciliationRoutes = require("./routes/reconciliation");
const logger     = require("./utils/logger");

const app  = express();
const PORT = process.env.PORT || 3004;

// ── Middleware ────────────────────────────────────────────────
app.use(helmet());
app.use(pinoHttp({ logger }));

// ── Health ────────────────────────────────────────────────────
app.get("/health", (req, res) => res.json({ status: "ok", service: "gst-reconciliation-service" }));
app.get("/ready",  (req, res) => {
  const dbOk = mongoose.connection.readyState === 1;
  if (dbOk) res.json({ status: "ready" });
  else res.status(503).json({ status: "not ready", db: "disconnected" });
});

// ── Routes ────────────────────────────────────────────────────
app.use("/api/v1/gst", reconciliationRoutes);

// ── 404 ───────────────────────────────────────────────────────
app.use((req, res) => res.status(404).json({ error: "Route not found" }));

// ── Global error handler ──────────────────────────────────────
app.use((err, req, res, _next) => {
  logger.error({ err }, "Unhandled error");
  res.status(err.status || 500).json({ error: err.message || "Internal server error" });
});

// ── MongoDB + Server start ────────────────────────────────────
async function start() {
  await mongoose.connect(process.env.MONGO_URI || "mongodb://localhost:27017/aura_gst", {
    maxPoolSize: 50,
    serverSelectionTimeoutMS: 10_000,
  });
  logger.info("MongoDB connected");

  const server = app.listen(PORT, () => {
    logger.info(`GST Reconciliation Service listening on port ${PORT}`);
  });

  const shutdown = async (sig) => {
    logger.info(`${sig} received — shutting down`);
    server.close(async () => {
      await mongoose.disconnect();
      process.exit(0);
    });
  };

  process.on("SIGTERM", () => shutdown("SIGTERM"));
  process.on("SIGINT",  () => shutdown("SIGINT"));
}

start().catch((err) => {
  logger.error({ err }, "Failed to start service");
  process.exit(1);
});

module.exports = app;
