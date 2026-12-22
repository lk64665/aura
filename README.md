# Aura Platform

A comprehensive microservices platform combining AI-powered assistance, intelligent credit scoring, and GST reconciliation capabilities. Built with scalability and modularity in mind.

## 📋 Overview

Aura Platform is a multi-service architecture that provides:

- **AI Assistant Service**: RAG-based intelligent assistant for context-aware responses
- **Credit Scoring Service**: ML-powered credit evaluation and price oracle integration
- **GST Reconciliation Service**: Automated GST invoice matching and reconciliation

## 🏗️ Architecture

The platform is built on a microservices architecture with the following components:

```
┌─────────────────────────────────────────────────────┐
│                    Nginx (Reverse Proxy)            │
└──────────┬──────────────┬──────────────┬────────────┘
           │              │              │
      ┌────▼────┐    ┌────▼────┐   ┌────▼─────┐
      │   AI    │    │ Credit  │   │   GST    │
      │Assistant│    │ Scoring │   │Reconcile │
      │ Service │    │ Service │   │ Service  │
      └────┬────┘    └────┬────┘   └────┬─────┘
           │              │              │
      ┌────▼──────────────▼──────────────▼─────┐
      │     Docker Containers / Kubernetes      │
      └────────────────────────────────────────┘
```

## 📁 Project Structure

```
aura-platform/
├── ai-assistant-service/      # Python FastAPI service
│   ├── app/
│   │   ├── main.py            # Application entry point
│   │   ├── agent/             # AI agent implementation
│   │   ├── rag/               # RAG pipeline & vector store
│   │   ├── tools/             # AI tools & utilities
│   │   ├── prompts/           # Prompt templates
│   │   ├── routers/           # API routes
│   │   ├── middleware/        # Security & auth middleware
│   │   ├── schemas/           # Pydantic models
│   │   └── config/            # Configuration management
│   ├── tests/                 # Unit tests
│   ├── Dockerfile
│   ├── requirements.txt
│   └── k8s/                   # Kubernetes deployment
│
├── credit-scoring-service/    # Python FastAPI service
│   ├── app/
│   │   ├── main.py
│   │   ├── models/            # ML models (credit, price oracle)
│   │   ├── services/          # Business logic
│   │   ├── routers/           # API routes
│   │   ├── schemas/           # Data models
│   │   ├── middleware/        # Security & auth
│   │   └── config.py          # Configuration
│   ├── tests/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── k8s/
│
├── gst-reconciliation-service/ # Node.js service
│   ├── src/
│   │   ├── index.js           # Application entry point
│   │   ├── parsers/           # Invoice parsing
│   │   ├── matchers/          # Fuzzy matching logic
│   │   ├── generators/        # GST report generation
│   │   ├── ledger/            # Immutable ledger
│   │   ├── pipelines/         # Reconciliation pipeline
│   │   ├── validators/        # Schema validation
│   │   ├── routes/            # API routes
│   │   └── tests/
│   ├── package.json
│   └── Dockerfile
│
├── nginx/                     # Reverse proxy configuration
│   └── nginx.conf
│
├── scripts/                   # Database initialization
│   ├── mongo/
│   └── postgres/
│
├── docker-compose.yml         # Multi-container orchestration
├── ci-cd.yml                  # CI/CD pipeline configuration
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- **Docker** and **Docker Compose** (v20.10+)
- **Kubernetes** (optional, for production deployment)
- **Python 3.9+** (for local development)
- **Node.js 16+** (for GST service local development)
- **Git**

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/lk64665/aura.git
   cd aura
   ```

2. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

3. **Build and start services**
   ```bash
   docker-compose up -d
   ```

4. **Verify services are running**
   ```bash
   docker-compose ps
   ```

## 📦 Services

### AI Assistant Service (Compose port: 9000)

Python FastAPI service providing intelligent assistance with RAG capabilities.

**Key Features:**
- Context-aware responses using RAG pipeline
- Vector similarity search
- Custom tool integration
- Security middleware & authentication

**API Endpoints:**
```
POST /api/assistant/query      # Submit query to assistant
GET  /api/assistant/status     # Service health check
```

**Setup:**
```bash
cd ai-assistant-service
pip install -r requirements.txt
python -m app.main
```

### Credit Scoring Service (Compose port: 8000)

Python FastAPI service for credit evaluation and price oracle functionality.

**Key Features:**
- ML-based credit scoring models
- Price oracle integration
- Real-time scoring API
- Model registry management

**API Endpoints:**
```
POST /api/credit/score         # Calculate credit score
POST /api/price/oracle         # Get price predictions
GET  /api/health               # Health check
```

**Setup:**
```bash
cd credit-scoring-service
pip install -r requirements.txt
python -m app.main
```

### GST Reconciliation Service (Compose internal port: 3004)

Node.js service for automated GST invoice processing and reconciliation.

**Key Features:**
- Invoice parsing & validation
- Fuzzy matching for invoice reconciliation
- GST report generation
- Immutable ledger tracking

**API Endpoints:**
```
POST /api/reconciliation/process   # Process invoices
POST /api/reports/generate         # Generate GST reports
GET  /api/ledger/history           # View transaction history
```

**Setup:**
```bash
cd gst-reconciliation-service
npm install
npm start
```

## 🐳 Docker Deployment

### Start all services

```bash
docker-compose up -d
```

### View logs

```bash
docker-compose logs -f [service-name]
```

### Stop services

```bash
docker-compose down
```

### Build specific service

```bash
docker-compose build [service-name]
```

## ☸️ Kubernetes Deployment

Deploy to Kubernetes cluster:

```bash
kubectl apply -f ai-assistant-service/k8s/deployment.yaml
kubectl apply -f credit-scoring-service/k8s/deployment.yaml
kubectl apply -f gst-reconciliation-service/k8s/deployment.yaml
```

Monitor deployments:

```bash
kubectl get deployments
kubectl get pods
kubectl describe service [service-name]
```

## 🧪 Testing

### Run all tests

```bash
docker-compose up -d
docker-compose exec ai-assistant-service pytest tests/
docker-compose exec credit-scoring-service pytest tests/
```

### Python services

```bash
cd ai-assistant-service
pytest tests/ -v
```

```bash
cd credit-scoring-service
pytest tests/ -v
```

### Node.js service

```bash
cd gst-reconciliation-service
npm test
```

## 🔒 Security

- **Authentication**: JWT-based middleware for all services
- **Authorization**: Role-based access control (RBAC)
- **Encryption**: TLS/SSL for data in transit
- **Environment Variables**: Sensitive data stored in `.env` files (not committed)
- **Dependencies**: Regular security updates and vulnerability scanning

## 📊 Database

Services use:
- **PostgreSQL**: Credit scoring service data
- **MongoDB**: AI assistant vector store (optional)
- **In-Memory Ledger**: GST reconciliation immutable records

Initialize databases:

```bash
# PostgreSQL
psql -U postgres -f scripts/postgres/init.sql

# MongoDB (if using)
mongosh < scripts/mongo/init.js
```

## 🔄 CI/CD Pipeline

Automated tests and deployments are configured in `ci-cd.yml`. The pipeline includes:
- Code linting and formatting checks
- Unit and integration tests
- Docker image building and pushing
- Kubernetes deployment automation

## 🛠️ Development

### Local Setup

1. Create Python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r ai-assistant-service/requirements.txt
   pip install -r credit-scoring-service/requirements.txt
   ```

3. Run services locally:
   ```bash
   python -m ai-assistant-service.app.main
   python -m credit-scoring-service.app.main
   npm --prefix gst-reconciliation-service start
   ```

### Code Style

- **Python**: PEP 8 (enforced with flake8, pylint)
- **JavaScript**: ESLint configuration provided
- **Type Hints**: Required for all Python code

## 📝 API Documentation

Interactive API docs available at:
- AI Assistant: `http://localhost:9000/docs`
- Credit Scoring: `http://localhost:8000/docs`
- GST Reconciliation: internal Compose service `gst-reconciliation-service:3004` (not directly published to the host; use the configured reverse proxy).

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For issues, questions, or contributions, please open an issue on GitHub.

## 🎯 Roadmap

- [ ] Advanced ML model ensemble for credit scoring
- [ ] Real-time analytics dashboard
- [ ] Multi-language support for GST reconciliation
- [ ] Mobile application
- [ ] GraphQL API layer
- [ ] Advanced caching strategy

---

**Last Updated**: April 2026  
**Version**: 1.0.0


[Privacy, terms and release review (draft)](PRIVACY-REVIEW.md)
