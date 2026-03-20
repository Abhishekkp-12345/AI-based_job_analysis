import pandas as pd
import json, random, os

random.seed(42)

# ── Kaggle Resume Dataset schema: snehaanbhawal/resume-dataset
# Columns: ID, Resume_str, Resume_html, Category

CATEGORIES = [
    "Data Science", "HR", "Advocate", "Arts", "Web Designing",
    "Mechanical Engineer", "Sales", "Health and fitness", "Civil Engineer",
    "Java Developer", "Business Analyst", "SAP Developer", "Automobile",
    "Accountant", "Aviation", "Chef", "Finance", "Apparel",
    "Information-Technology", "Construction", "Public Relations",
    "Testing", "Digital-Media", "Agriculture", "Designing",
    "Operations Manager", "ETL Developer", "Python Developer",
    "DevOps Engineer", "Network Security Engineer",
]

SKILL_POOL = {
    "Data Science": ["Python", "R", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch",
                     "pandas", "NumPy", "scikit-learn", "SQL", "Tableau", "Power BI",
                     "NLP", "Computer Vision", "Statistics", "Jupyter", "Spark", "Hadoop"],
    "Web Designing": ["HTML", "CSS", "JavaScript", "React", "Vue.js", "Angular", "Figma",
                      "Adobe XD", "Bootstrap", "Tailwind CSS", "WordPress", "Photoshop", "SEO"],
    "Java Developer": ["Java", "Spring Boot", "Hibernate", "Maven", "Gradle", "MySQL",
                       "REST APIs", "Microservices", "Docker", "JUnit", "Git", "Jenkins"],
    "Python Developer": ["Python", "Django", "FastAPI", "Flask", "PostgreSQL", "Redis",
                         "Celery", "Docker", "Kubernetes", "REST APIs", "GraphQL", "pytest"],
    "DevOps Engineer": ["Docker", "Kubernetes", "Terraform", "Ansible", "AWS", "Azure",
                        "GCP", "Jenkins", "GitHub Actions", "Linux", "Bash", "Prometheus", "Grafana"],
    "Information-Technology": ["Python", "Java", "SQL", "Linux", "Networking", "AWS",
                                "Cybersecurity", "Active Directory", "VMware", "PowerShell"],
    "Business Analyst": ["SQL", "Tableau", "Excel", "Power BI", "JIRA", "Agile", "Scrum",
                         "Requirements Analysis", "UML", "Stakeholder Management"],
    "Finance": ["Excel", "SQL", "Python", "Bloomberg", "SAP", "Financial Modeling",
                "Risk Analysis", "Accounting", "Power BI", "VBA"],
    "HR": ["Recruitment", "Onboarding", "HRMS", "Excel", "Communication",
           "Talent Management", "Performance Review", "Compensation"],
    "Testing": ["Selenium", "JUnit", "TestNG", "Python", "Postman", "JIRA",
                "API Testing", "Load Testing", "Regression Testing", "Cypress"],
    "ETL Developer": ["SQL", "Python", "Informatica", "SSIS", "Spark", "Kafka",
                      "Hadoop", "Data Warehousing", "AWS Glue", "dbt"],
    "Network Security Engineer": ["Firewalls", "IDS/IPS", "Wireshark", "Python",
                                   "SIEM", "Penetration Testing", "CompTIA Security+",
                                   "VPN", "Linux", "AWS Security"],
}
# Fill missing categories with generic IT skills
for cat in CATEGORIES:
    if cat not in SKILL_POOL:
        SKILL_POOL[cat] = ["Communication", "MS Office", "Leadership", "Problem Solving",
                           "Project Management", "Teamwork"]

EXPERIENCE_TEMPLATES = [
    ("{n} years of experience in {cat}", 1, 12),
    ("Fresher with strong foundation in {cat}", 0, 0),
    ("Senior professional with {n}+ years in {cat}", 5, 15),
    ("{n} years working as {role}", 2, 8),
]

EDUCATION = [
    "B.Tech in Computer Science", "B.E. in Information Technology",
    "M.Tech in Data Science", "MBA", "B.Sc Computer Science",
    "M.Sc Statistics", "B.Com", "BBA", "M.E. Software Engineering",
    "PhD in Machine Learning",
]

COMPANIES = [
    "TCS", "Infosys", "Wipro", "Accenture", "HCL", "IBM", "Cognizant",
    "Tech Mahindra", "Capgemini", "Oracle", "Microsoft", "Google",
    "Amazon", "Flipkart", "Zomato", "Paytm", "Byju's", "Freshworks",
]

def make_resume(idx, category):
    skills = SKILL_POOL.get(category, SKILL_POOL["Information-Technology"])
    selected_skills = random.sample(skills, min(random.randint(4, 10), len(skills)))
    exp_years = random.randint(0, 12)
    edu = random.choice(EDUCATION)
    company1 = random.choice(COMPANIES)
    company2 = random.choice([c for c in COMPANIES if c != company1])

    first = random.choice(["Rahul","Priya","Arun","Sneha","Vikram","Anjali","Kiran","Deepak","Neha","Suresh"])
    last = random.choice(["Sharma","Patel","Kumar","Singh","Verma","Nair","Reddy","Joshi","Mehta","Iyer"])
    name = f"{first} {last}"

    resume_text = f"""{name}
{category} Professional | {name.lower().replace(' ','.')}@gmail.com

SUMMARY
{'Experienced' if exp_years > 3 else 'Motivated'} {category} professional with {exp_years} years of expertise.
Skilled in {', '.join(selected_skills[:5])}.

EXPERIENCE
{'Senior ' if exp_years > 5 else ''}{category} — {company1} ({'2019' if exp_years > 4 else '2022'} – Present)
- Worked on {selected_skills[0]} and {selected_skills[1] if len(selected_skills)>1 else 'related technologies'}
- Delivered projects using {selected_skills[2] if len(selected_skills)>2 else 'industry tools'}
- Collaborated in Agile/Scrum teams

{category} Intern — {company2} ({'2018' if exp_years > 5 else '2021'} – {'2019' if exp_years > 5 else '2022'})
- Gained hands-on experience with {selected_skills[-1]}

EDUCATION
{edu} — State University, {'2018' if exp_years > 4 else '2021'}

SKILLS
{', '.join(selected_skills)}

CERTIFICATIONS
- {selected_skills[0]} Professional Certification
"""
    return {
        "ID": idx,
        "Category": category,
        "Resume_str": resume_text.strip(),
        "Resume_html": f"<html><body><pre>{resume_text.strip()}</pre></body></html>",
        "skills_extracted": selected_skills,
        "experience_years": exp_years,
        "education": edu,
    }

rows = []
per_cat = 10
for cat in CATEGORIES:
    for i in range(per_cat):
        rows.append(make_resume(len(rows) + 1, cat))

df = pd.DataFrame(rows)
out_path = "/home/claude/dataset-integration/data/synthetic/resume_dataset.csv"
df.to_csv(out_path, index=False)

# Also save the skills column as JSON for quick lookup
skills_lookup = df[["ID","Category","skills_extracted","experience_years"]].copy()
skills_lookup["skills_extracted"] = skills_lookup["skills_extracted"].apply(json.dumps)
skills_lookup.to_csv("/home/claude/dataset-integration/data/synthetic/resume_skills_lookup.csv", index=False)

print(f"✅ Generated {len(df)} synthetic resumes across {df['Category'].nunique()} categories")
print(f"\nCategory distribution:")
print(df["Category"].value_counts().to_string())
print(f"\nSample row:")
print(df.iloc[0][["ID","Category","experience_years","skills_extracted"]])
print(f"\nSaved to: {out_path}")
