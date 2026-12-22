#!/usr/bin/env python3
"""
Regenerates data/employees.csv deterministically (fixed seed), so every
number reported in the paper can be reproduced from scratch.

The table is synthetic. It is shaped to exercise the parts of the system
the paper actually claims something about:
  - several departments, so filters have something to cut on
  - numeric salary (not a band), so compute_metric and rank have a real
    continuous variable to work with
  - join dates spread across years, so date thresholds partition the set
  - attendance and leave columns, so there is more than one metric to
    request and the system has to pick the right one
  - deliberately uneven department sizes, so a wrong filter produces a
    visibly wrong row count rather than an ambiguous one
"""
import random
import csv
import os

random.seed(42)

FIRST = ["Rohan", "Ananya", "Karan", "Priya", "Suresh", "Divya", "Arjun", "Neha",
         "Vikram", "Ishita", "Farhan", "Sneha", "Aditya", "Pooja", "Manish",
         "Ritu", "Deepak", "Kavya", "Rahul", "Sonal", "Nikhil", "Meera",
         "Sanjay", "Tara", "Imran", "Lakshmi", "Varun", "Anjali", "Rajesh",
         "Swati", "Gaurav", "Nandini", "Harsh", "Preeti", "Amit", "Shreya",
         "Vivek", "Rekha", "Tarun", "Jyoti", "Mohit", "Aarti", "Siddharth",
         "Nisha", "Rakesh", "Payal", "Ashish", "Komal", "Devesh", "Bhavna",
         "Naveen", "Ruchi", "Sameer", "Alka", "Kunal", "Sarita", "Yash",
         "Madhavi", "Girish", "Trisha"]

LAST = ["Mehta", "Iyer", "Verma", "Nair", "Kumar", "Rao", "Malhotra", "Sharma",
        "Singh", "Ghosh", "Ali", "Kulkarni", "Joshi", "Reddy", "Gupta",
        "Agarwal", "Chawla", "Pillai", "Bansal", "Mishra", "Desai", "Menon",
        "Kapoor", "Bose", "Khan", "Shetty", "Chopra", "Saxena", "Tiwari",
        "Bhatt"]

# Deliberately uneven sizes: a wrong department filter yields an obviously
# wrong count, which is what makes execution-level scoring unambiguous.
DEPT_PLAN = {
    "Finance":    (12, ["Analyst", "Senior Analyst", "Finance Manager", "Controller"]),
    "HR":         (8,  ["Recruiter", "HR Executive", "HR Manager"]),
    "Operations": (14, ["Ops Executive", "Ops Lead", "Ops Manager"]),
    "Sales":      (11, ["Sales Executive", "Sales Manager", "Account Manager"]),
    "IT":         (10, ["Software Engineer", "QA Engineer", "DevOps Engineer", "IT Manager"]),
    "Marketing":  (5,  ["Marketing Executive", "Brand Manager"]),
}

LOCATIONS = ["Bengaluru", "Noida", "Pune", "Hyderabad", "Mumbai"]

SALARY_BY_SENIORITY = {
    "junior": (380000, 720000),
    "mid":    (720000, 1350000),
    "senior": (1350000, 2600000),
}


def seniority_for(role: str) -> str:
    if any(k in role for k in ("Manager", "Controller", "Lead")):
        return "senior"
    if "Senior" in role:
        return "mid"
    return random.choice(["junior", "mid"])


def main():
    rows = []
    eid = 1
    names_used = set()

    for dept, (count, roles) in DEPT_PLAN.items():
        for _ in range(count):
            while True:
                name = f"{random.choice(FIRST)} {random.choice(LAST)}"
                if name not in names_used:
                    names_used.add(name)
                    break
            role = random.choice(roles)
            sen = seniority_for(role)
            lo, hi = SALARY_BY_SENIORITY[sen]
            salary = int(round(random.uniform(lo, hi), -3))

            year = random.choice([2014, 2015, 2016, 2017, 2018, 2019,
                                   2020, 2021, 2022, 2023, 2024, 2025])
            month = random.randint(1, 12)
            day = random.randint(1, 28)

            rows.append({
                "employee_id": f"E{eid:03d}",
                "name": name,
                "department": dept,
                "role": role,
                "location": random.choice(LOCATIONS),
                "join_date": f"{year}-{month:02d}-{day:02d}",
                "salary": salary,
                "performance_score": round(random.uniform(2.6, 4.9), 1),
                "attendance_pct": round(random.uniform(78.0, 99.5), 1),
                "leaves_taken": random.randint(0, 24),
                "status": "Active",
            })
            eid += 1

    out = os.path.join(os.path.dirname(__file__), "employees.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} rows to {out}")
    for dept, (count, _) in DEPT_PLAN.items():
        print(f"  {dept:<12} {count}")


if __name__ == "__main__":
    main()
