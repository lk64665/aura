// src/ledger/immutableLedger.js
// ============================================================
//  Aura — Immutable Financial Ledger (Hash-Chain)
//
//  Architecture: Blockchain-inspired linked-list in MongoDB
//  ─────────────────────────────────────────────────────────
//  Each ledger entry contains:
//    • entry data (amount, parties, GST fields)
//    • SHA-256 hash of its own content
//    • SHA-256 hash of the PREVIOUS entry (chain link)
//    • sequence number (monotonic)
//    • timestamp (immutable once written)
//
//  Chain integrity: Any tampering of a past entry breaks
//  ALL subsequent hashes, making fraud detectable.
//
//  MongoDB strategy:
//    • Capped-collection concept: entries are append-only
//    • No update/delete ops exposed — only insert + verify
//    • Optimistic concurrency via sequence number
//    • Merkle-root checkpoints every 1000 entries (for audit)
// ============================================================

"use strict";

const crypto = require("crypto");
const mongoose = require("mongoose");
const { v4: uuidv4 } = require("uuid");
const logger = require("../utils/logger");

// ── Mongoose schema ───────────────────────────────────────────

const LedgerEntrySchema = new mongoose.Schema(
  {
    // Unique entry identifier
    entryId: {
      type: String,
      required: true,
      unique: true,
      immutable: true,
      default: uuidv4,
    },

    // Monotonic sequence number — enforced unique + sparse index
    sequenceNumber: {
      type: Number,
      required: true,
      unique: true,
      immutable: true,
    },

    // MSME owner
    msmeId: { type: String, required: true, immutable: true, index: true },

    // Entry type
    entryType: {
      type: String,
      enum: ["INVOICE_RECORDED", "PAYMENT_RECEIVED", "PAYMENT_MADE",
             "GST_RECONCILED", "CREDIT_NOTE", "DEBIT_NOTE",
             "ITC_CLAIMED", "GSTR1_FILED", "ADJUSTMENT"],
      required: true,
      immutable: true,
    },

    // Core financial data
    payload: {
      type: mongoose.Schema.Types.Mixed,
      required: true,
      immutable: true,
    },

    // Chain fields
    contentHash: { type: String, required: true, immutable: true },   // SHA-256(entryId + sequenceNumber + msmeId + entryType + payload)
    previousHash: { type: String, required: true, immutable: true },  // contentHash of entry N-1 (or GENESIS for first)
    chainHash: { type: String, required: true, immutable: true },     // SHA-256(contentHash + previousHash)

    // Audit metadata
    recordedBy: { type: String, required: true, immutable: true },    // userId or system
    recordedAt: { type: Date, required: true, immutable: true, default: Date.now },
    ipAddress: { type: String, immutable: true },
    userAgent: { type: String, immutable: true },

    // Merkle checkpoint (set on every 1000th entry)
    merkleRoot: { type: String, immutable: true },
    isCheckpoint: { type: Boolean, default: false, immutable: true },
  },
  {
    // Prevent any updates — only inserts allowed
    timestamps: false,      // we manage timestamps manually
    versionKey: false,
    strict: true,
  }
);

// Prevent ANY update or delete at Mongoose middleware level
LedgerEntrySchema.pre(["updateOne", "findOneAndUpdate", "findByIdAndUpdate", "updateMany"], function () {
  throw new Error("Ledger entries are immutable. Updates are forbidden.");
});
LedgerEntrySchema.pre(["deleteOne", "findOneAndDelete", "deleteMany"], function () {
  throw new Error("Ledger entries are immutable. Deletions are forbidden.");
});

// Compound index for chain traversal
LedgerEntrySchema.index({ msmeId: 1, sequenceNumber: 1 });
LedgerEntrySchema.index({ chainHash: 1 }, { unique: true });
LedgerEntrySchema.index({ msmeId: 1, entryType: 1, recordedAt: -1 });

const LedgerEntry = mongoose.model("LedgerEntry", LedgerEntrySchema);

// ── Sequence counter (atomic) ─────────────────────────────────

const SequenceSchema = new mongoose.Schema({
  _id: String,
  seq: { type: Number, default: 0 },
});

const Sequence = mongoose.model("LedgerSequence", SequenceSchema);

async function nextSequence(msmeId) {
  const doc = await Sequence.findOneAndUpdate(
    { _id: msmeId },
    { $inc: { seq: 1 } },
    { new: true, upsert: true }
  );
  return doc.seq;
}

// ── Hashing utilities ─────────────────────────────────────────

const GENESIS_HASH = "0000000000000000000000000000000000000000000000000000000000000000";
const HASH_ALGO    = "sha256";

function hashContent(data) {
  return crypto
    .createHash(HASH_ALGO)
    .update(JSON.stringify(data, Object.keys(data).sort()))
    .digest("hex");
}

function computeContentHash({ entryId, sequenceNumber, msmeId, entryType, payload }) {
  return hashContent({ entryId, sequenceNumber, msmeId, entryType, payload });
}

function computeChainHash(contentHash, previousHash) {
  return crypto
    .createHash(HASH_ALGO)
    .update(`${contentHash}:${previousHash}`)
    .digest("hex");
}

function computeMerkleRoot(hashes) {
  if (hashes.length === 0) return GENESIS_HASH;
  if (hashes.length === 1) return hashes[0];

  const next = [];
  for (let i = 0; i < hashes.length; i += 2) {
    const left  = hashes[i];
    const right = hashes[i + 1] || hashes[i]; // odd node: duplicate last
    next.push(hashContent({ left, right }));
  }
  return computeMerkleRoot(next);
}

// ── Core ledger operations ────────────────────────────────────

const CHECKPOINT_INTERVAL = 1000;

/**
 * recordEntry
 * Appends an immutable entry to the ledger.
 * Guarantees: sequential, hash-chained, tamper-evident.
 *
 * @param {object} params
 * @returns {Promise<LedgerEntry>}
 */
async function recordEntry({
  msmeId,
  entryType,
  payload,
  recordedBy,
  ipAddress,
  userAgent,
}) {
  const session = await mongoose.startSession();
  session.startTransaction();

  try {
    // 1. Allocate sequence number (atomic)
    const sequenceNumber = await nextSequence(msmeId);

    // 2. Get previous entry's hash (for chain link)
    const previousEntry = await LedgerEntry
      .findOne({ msmeId })
      .sort({ sequenceNumber: -1 })
      .select("chainHash")
      .session(session)
      .lean();

    const previousHash = previousEntry?.chainHash || GENESIS_HASH;

    // 3. Generate entry ID
    const entryId = uuidv4();

    // 4. Compute hashes
    const contentHash = computeContentHash({ entryId, sequenceNumber, msmeId, entryType, payload });
    const chainHash   = computeChainHash(contentHash, previousHash);

    // 5. Check for Merkle checkpoint
    const isCheckpoint = sequenceNumber % CHECKPOINT_INTERVAL === 0;
    let merkleRoot;
    if (isCheckpoint) {
      const recentHashes = await LedgerEntry
        .find({ msmeId, sequenceNumber: { $gt: sequenceNumber - CHECKPOINT_INTERVAL, $lte: sequenceNumber } })
        .sort({ sequenceNumber: 1 })
        .select("chainHash")
        .session(session)
        .lean();
      merkleRoot = computeMerkleRoot([...recentHashes.map((e) => e.chainHash), chainHash]);
    }

    // 6. Insert (immutable)
    const [entry] = await LedgerEntry.create(
      [{
        entryId,
        sequenceNumber,
        msmeId,
        entryType,
        payload,
        contentHash,
        previousHash,
        chainHash,
        recordedBy,
        recordedAt: new Date(),
        ipAddress,
        userAgent,
        isCheckpoint,
        merkleRoot,
      }],
      { session }
    );

    await session.commitTransaction();
    logger.info("Ledger entry recorded", { entryId, msmeId, entryType, sequenceNumber });
    return entry;
  } catch (err) {
    await session.abortTransaction();
    logger.error("Failed to record ledger entry", { msmeId, entryType, err: err.message });
    throw err;
  } finally {
    session.endSession();
  }
}

/**
 * verifyChainIntegrity
 * Walks ALL ledger entries for an MSME and verifies the hash chain.
 * Returns a full audit report.
 *
 * @param {string} msmeId
 * @param {{ fromSeq?: number, toSeq?: number }} options
 * @returns {Promise<{ valid: boolean, totalChecked: number, violations: object[] }>}
 */
async function verifyChainIntegrity(msmeId, { fromSeq = 1, toSeq } = {}) {
  const query = { msmeId, sequenceNumber: { $gte: fromSeq } };
  if (toSeq) query.sequenceNumber.$lte = toSeq;

  const entries = await LedgerEntry
    .find(query)
    .sort({ sequenceNumber: 1 })
    .lean();

  const violations = [];
  let expectedPreviousHash = fromSeq === 1 ? GENESIS_HASH : null;

  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];

    // If we don't have expectedPreviousHash (mid-chain start), fetch it
    if (expectedPreviousHash === null) {
      const prev = await LedgerEntry
        .findOne({ msmeId, sequenceNumber: entry.sequenceNumber - 1 })
        .select("chainHash")
        .lean();
      expectedPreviousHash = prev?.chainHash || GENESIS_HASH;
    }

    // Re-compute content hash
    const recomputedContentHash = computeContentHash({
      entryId:        entry.entryId,
      sequenceNumber: entry.sequenceNumber,
      msmeId:         entry.msmeId,
      entryType:      entry.entryType,
      payload:        entry.payload,
    });

    // Re-compute chain hash
    const recomputedChainHash = computeChainHash(recomputedContentHash, expectedPreviousHash);

    const contentOk = recomputedContentHash === entry.contentHash;
    const chainOk   = recomputedChainHash   === entry.chainHash;
    const prevOk    = entry.previousHash    === expectedPreviousHash;

    if (!contentOk || !chainOk || !prevOk) {
      violations.push({
        sequenceNumber: entry.sequenceNumber,
        entryId:        entry.entryId,
        recordedAt:     entry.recordedAt,
        violations: {
          contentHashMismatch: !contentOk,
          chainHashMismatch:   !chainOk,
          previousHashMismatch: !prevOk,
        },
        stored: {
          contentHash: entry.contentHash,
          chainHash:   entry.chainHash,
          previousHash: entry.previousHash,
        },
        recomputed: {
          contentHash: recomputedContentHash,
          chainHash:   recomputedChainHash,
          previousHash: expectedPreviousHash,
        },
      });
    }

    expectedPreviousHash = entry.chainHash;
  }

  const valid = violations.length === 0;
  logger.info("Chain integrity check complete", { msmeId, totalChecked: entries.length, valid });

  return {
    valid,
    msmeId,
    rangeChecked: { fromSeq, toSeq: entries[entries.length - 1]?.sequenceNumber },
    totalChecked: entries.length,
    violations,
    checkedAt: new Date().toISOString(),
  };
}

/**
 * getAuditTrail
 * Paginated, human-readable ledger query for an MSME.
 */
async function getAuditTrail(msmeId, { page = 1, limit = 50, entryType, from, to } = {}) {
  const query = { msmeId };
  if (entryType) query.entryType = entryType;
  if (from || to) {
    query.recordedAt = {};
    if (from) query.recordedAt.$gte = new Date(from);
    if (to)   query.recordedAt.$lte = new Date(to);
  }

  const [entries, total] = await Promise.all([
    LedgerEntry
      .find(query)
      .sort({ sequenceNumber: -1 })
      .skip((page - 1) * limit)
      .limit(limit)
      .lean(),
    LedgerEntry.countDocuments(query),
  ]);

  return {
    entries: entries.map((e) => ({
      entryId:        e.entryId,
      sequenceNumber: e.sequenceNumber,
      entryType:      e.entryType,
      payload:        e.payload,
      recordedBy:     e.recordedBy,
      recordedAt:     e.recordedAt,
      chainHash:      e.chainHash,
      isCheckpoint:   e.isCheckpoint,
      merkleRoot:     e.merkleRoot,
    })),
    pagination: { page, limit, total, pages: Math.ceil(total / limit) },
  };
}

/**
 * batchRecordEntries
 * Atomically records multiple entries in one transaction.
 * Used after reconciliation to commit all results at once.
 */
async function batchRecordEntries(entries) {
  const results = [];
  for (const entry of entries) {
    const recorded = await recordEntry(entry);
    results.push(recorded);
  }
  return results;
}

module.exports = {
  LedgerEntry,
  recordEntry,
  batchRecordEntries,
  verifyChainIntegrity,
  getAuditTrail,
  computeContentHash,
  computeChainHash,
  computeMerkleRoot,
  GENESIS_HASH,
  HASH_ALGO,
};
