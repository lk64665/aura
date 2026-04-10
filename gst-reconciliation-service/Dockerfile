# ============================================================
#  Aura — GST Reconciliation Service Dockerfile
#  Node.js 20 | Single stage | Non-root
#  Note: No package-lock.json — using npm install instead of npm ci
# ============================================================

FROM node:20-alpine

WORKDIR /app

RUN apk add --no-cache dumb-init wget

ENV NODE_ENV=production

# Copy package.json and install dependencies
COPY package.json ./
RUN npm install --omit=dev && npm cache clean --force

# Copy source code
COPY src ./src

# Create non-root user
RUN addgroup -g 1001 -S nodejs && adduser -S aura -u 1001 -G nodejs

USER aura

EXPOSE 3004

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD wget --quiet --tries=1 --spider http://localhost:3004/health || exit 1

CMD ["dumb-init", "node", "src/index.js"]
