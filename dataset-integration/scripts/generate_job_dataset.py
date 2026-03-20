import pandas as pd
import json, random

random.seed(99)

# ── Mirrors: Job Title and Job Description Dataset on Kaggle
# Columns: Job Title, Job Description, Company, Location, Salary, Skills_Required

JOB_TEMPLATES = [
    {
        "title": "Senior Data Scientist",
        "company_pool": ["Google", "Microsoft", "Amazon", "Meta", "Netflix", "Uber", "Airbnb"],
        "skills": ["Python", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch",
                   "SQL", "Spark", "Statistics", "NLP", "scikit-learn", "Tableau", "AWS"],
        "salary_range": (120000, 200000),
        "description_template": """We are looking for a Senior Data Scientist to join our AI/ML team.

RESPONSIBILITIES:
- Build and deploy ML models at scale
- Conduct statistical analysis and A/B testing
- Work with large datasets using Python and Spark
- Collaborate with product and engineering teams
- Mentor junior data scientists

REQUIREMENTS:
- 5+ years of data science experience
- Strong proficiency in Python, R, or Scala
- Experience with TensorFlow or PyTorch
- Deep knowledge of statistics and ML algorithms
- Experience with cloud platforms (AWS/GCP/Azure)
- Strong SQL skills and data pipeline experience

NICE TO HAVE:
- PhD in quantitative field
- Publications in ML conferences
- Experience with NLP or Computer Vision"""
    },
    {
        "title": "Full Stack Software Engineer",
        "company_pool": ["Stripe", "Twilio", "Shopify", "Atlassian", "Notion", "Linear"],
        "skills": ["JavaScript", "TypeScript", "React", "Node.js", "Python", "PostgreSQL",
                   "Docker", "AWS", "GraphQL", "REST APIs", "Git", "Redis", "Kubernetes"],
        "salary_range": (110000, 180000),
        "description_template": """Join our engineering team as a Full Stack Software Engineer.

RESPONSIBILITIES:
- Design and build scalable web applications
- Work on both frontend (React/TypeScript) and backend (Node.js/Python)
- Architect RESTful APIs and GraphQL services
- Manage cloud infrastructure on AWS
- Participate in code reviews and technical planning

REQUIREMENTS:
- 3+ years full stack development experience
- Proficiency in JavaScript/TypeScript and React
- Backend experience with Node.js or Python
- Database design skills (PostgreSQL, MongoDB)
- Experience with Docker and CI/CD pipelines
- Strong Git workflow knowledge

NICE TO HAVE:
- Kubernetes experience
- Open source contributions
- Mobile development (React Native)"""
    },
    {
        "title": "DevOps / Site Reliability Engineer",
        "company_pool": ["HashiCorp", "Datadog", "PagerDuty", "Cloudflare", "DigitalOcean"],
        "skills": ["Docker", "Kubernetes", "Terraform", "Ansible", "AWS", "GCP", "Azure",
                   "Python", "Bash", "Linux", "Jenkins", "GitHub Actions", "Prometheus", "Grafana"],
        "salary_range": (115000, 175000),
        "description_template": """We're hiring a DevOps/SRE to scale our infrastructure.

RESPONSIBILITIES:
- Build and maintain CI/CD pipelines
- Manage Kubernetes clusters and containerized workloads
- Infrastructure as Code using Terraform and Ansible
- Monitor system reliability with Prometheus and Grafana
- Incident response and on-call rotations

REQUIREMENTS:
- 3+ years DevOps/SRE experience
- Expert-level Kubernetes and Docker
- Strong Terraform and IaC experience
- Cloud expertise: AWS, GCP, or Azure
- Scripting in Python and Bash
- Linux systems administration

NICE TO HAVE:
- CKA/AWS certifications
- Experience with service mesh (Istio)
- Security operations background"""
    },
    {
        "title": "Machine Learning Engineer",
        "company_pool": ["OpenAI", "Anthropic", "Hugging Face", "Cohere", "Scale AI"],
        "skills": ["Python", "PyTorch", "TensorFlow", "MLOps", "Docker", "Kubernetes",
                   "AWS SageMaker", "MLflow", "Airflow", "SQL", "Spark", "CUDA"],
        "salary_range": (130000, 220000),
        "description_template": """We're looking for an ML Engineer to productionize AI systems.

RESPONSIBILITIES:
- Train and deploy large-scale ML models
- Build MLOps pipelines (training, evaluation, deployment)
- Optimize model performance and inference latency
- Collaborate with research scientists to productionize models
- Design feature engineering pipelines

REQUIREMENTS:
- 4+ years ML engineering experience
- Expert Python skills with PyTorch or TensorFlow
- MLOps expertise: MLflow, Kubeflow, or SageMaker
- Strong understanding of ML algorithms
- Experience with distributed training
- Cloud ML platform experience

NICE TO HAVE:
- LLM fine-tuning experience
- CUDA/GPU optimization skills
- Research publications"""
    },
    {
        "title": "Frontend Engineer",
        "company_pool": ["Figma", "Vercel", "Netlify", "Canva", "Webflow"],
        "skills": ["JavaScript", "TypeScript", "React", "Vue.js", "CSS", "HTML",
                   "Tailwind CSS", "GraphQL", "Jest", "Webpack", "Performance Optimization"],
        "salary_range": (95000, 160000),
        "description_template": """Join our frontend team building beautiful, fast web experiences.

RESPONSIBILITIES:
- Build high-performance, accessible UIs in React/TypeScript
- Implement pixel-perfect designs with Tailwind CSS
- Write unit and integration tests with Jest/Cypress
- Optimize Core Web Vitals and performance
- Collaborate closely with design and product

REQUIREMENTS:
- 3+ years frontend development experience
- Expert-level React and TypeScript
- Strong CSS and responsive design skills
- Experience with testing frameworks
- Performance optimization knowledge
- Familiarity with GraphQL or REST APIs"""
    },
    {
        "title": "Data Engineer",
        "company_pool": ["Databricks", "Snowflake", "dbt Labs", "Fivetran", "Airbyte"],
        "skills": ["Python", "SQL", "Apache Spark", "Kafka", "Airflow", "dbt",
                   "Snowflake", "AWS", "GCP", "BigQuery", "Terraform", "Docker"],
        "salary_range": (110000, 175000),
        "description_template": """Build the data infrastructure that powers our analytics.

RESPONSIBILITIES:
- Design and maintain scalable data pipelines
- Build ELT/ETL workflows with Airflow and dbt
- Manage data warehouses (Snowflake/BigQuery)
- Implement real-time streaming with Kafka
- Ensure data quality and reliability

REQUIREMENTS:
- 3+ years data engineering experience
- Strong SQL and Python skills
- Experience with Spark or distributed computing
- Modern data stack expertise (dbt, Airflow, Kafka)
- Cloud data warehouse experience
- Data modeling and schema design skills"""
    },
    {
        "title": "Backend Software Engineer (Python)",
        "company_pool": ["Spotify", "Pinterest", "Reddit", "Discord", "Dropbox"],
        "skills": ["Python", "FastAPI", "Django", "PostgreSQL", "Redis", "Celery",
                   "Docker", "AWS", "GraphQL", "REST APIs", "Kafka", "Elasticsearch"],
        "salary_range": (105000, 170000),
        "description_template": """We need a Python backend engineer to scale our core services.

RESPONSIBILITIES:
- Design and build high-throughput Python microservices
- Architect REST and GraphQL APIs
- Optimize database schemas and queries (PostgreSQL)
- Build async task queues with Celery/Redis
- Write comprehensive tests and documentation

REQUIREMENTS:
- 3+ years Python backend experience
- Proficiency with FastAPI or Django
- Strong PostgreSQL and Redis knowledge
- Microservices architecture experience
- Docker and Kubernetes familiarity
- Experience with message queues (Kafka/RabbitMQ)"""
    },
    {
        "title": "Product Manager - AI/ML",
        "company_pool": ["Salesforce", "HubSpot", "Zendesk", "Intercom", "Freshworks"],
        "skills": ["Product Roadmap", "SQL", "A/B Testing", "JIRA", "Agile", "Stakeholder Management",
                   "Machine Learning Basics", "Data Analysis", "User Research", "OKRs"],
        "salary_range": (115000, 185000),
        "description_template": """Lead the product strategy for our AI-powered features.

RESPONSIBILITIES:
- Define product roadmap for ML-powered features
- Work closely with data science and engineering teams
- Conduct user research and synthesize insights
- Define success metrics and run A/B experiments
- Communicate product vision to stakeholders

REQUIREMENTS:
- 4+ years product management experience
- Experience shipping AI/ML products
- Strong data literacy (SQL, analytics tools)
- Excellent communication and leadership skills
- Agile/Scrum methodology experience

NICE TO HAVE:
- Technical background (CS or engineering degree)
- Experience with LLM products"""
    },
    {
        "title": "Cybersecurity / Information Security Engineer",
        "company_pool": ["CrowdStrike", "Palo Alto Networks", "SentinelOne", "Okta", "Cloudflare"],
        "skills": ["Penetration Testing", "SIEM", "Python", "Linux", "Firewalls", "IDS/IPS",
                   "AWS Security", "Wireshark", "CompTIA Security+", "CISSP", "Zero Trust"],
        "salary_range": (110000, 180000),
        "description_template": """Join our security team to protect critical infrastructure.

RESPONSIBILITIES:
- Conduct vulnerability assessments and penetration testing
- Monitor SIEM alerts and respond to incidents
- Design and implement Zero Trust architecture
- Harden cloud infrastructure security posture
- Security training and policy development

REQUIREMENTS:
- 4+ years information security experience
- Penetration testing and ethical hacking skills
- SIEM platforms (Splunk, Sentinel)
- Cloud security (AWS/Azure) expertise
- Security certifications (CISSP, CEH, OSCP)
- Scripting in Python or Bash"""
    },
    {
        "title": "Business Intelligence Analyst",
        "company_pool": ["McKinsey", "Deloitte", "EY", "KPMG", "BCG"],
        "skills": ["SQL", "Tableau", "Power BI", "Python", "Excel", "Data Modeling",
                   "Statistical Analysis", "Business Requirements", "ETL", "Looker"],
        "salary_range": (75000, 130000),
        "description_template": """Transform data into strategic business insights.

RESPONSIBILITIES:
- Build and maintain BI dashboards in Tableau/Power BI
- Write complex SQL queries for analysis
- Partner with business stakeholders on requirements
- Design data models and reporting frameworks
- Present findings to executive leadership

REQUIREMENTS:
- 2+ years BI/analytics experience
- Expert SQL skills
- Proficiency in Tableau or Power BI
- Business acumen and communication skills
- Experience with data warehouses
- Python or R a plus"""
    },
]

LOCATIONS = ["Remote", "New York, NY", "San Francisco, CA", "Seattle, WA",
             "Austin, TX", "Boston, MA", "Chicago, IL", "Los Angeles, CA",
             "Bengaluru, India", "Hyderabad, India", "London, UK", "Berlin, Germany"]

rows = []
jid = 1
for template in JOB_TEMPLATES:
    for _ in range(15):  # 15 postings per role
        company = random.choice(template["company_pool"])
        lo, hi = template["salary_range"]
        salary = random.randint(lo // 1000, hi // 1000) * 1000
        location = random.choice(LOCATIONS)
        skills_sample = random.sample(template["skills"], min(random.randint(6, 10), len(template["skills"])))

        rows.append({
            "Job_ID": jid,
            "Job_Title": template["title"],
            "Company": company,
            "Location": location,
            "Salary_USD": salary,
            "Job_Description": template["description_template"].strip(),
            "Skills_Required": ", ".join(skills_sample),
            "skills_list": skills_sample,
            "experience_required": random.randint(2, 7),
            "domain": template["title"].split()[0],
        })
        jid += 1

df = pd.DataFrame(rows)
out_path = "/home/claude/dataset-integration/data/synthetic/job_descriptions_dataset.csv"
df.to_csv(out_path, index=False)

print(f"✅ Generated {len(df)} job postings across {df['Job_Title'].nunique()} roles")
print(f"\nJob title distribution:")
print(df["Job_Title"].value_counts().to_string())
print(f"\nSalary stats:")
print(df["Salary_USD"].describe().to_string())
print(f"\nSaved to: {out_path}")
