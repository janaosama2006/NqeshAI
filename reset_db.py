import os
from dotenv import load_dotenv
from database import SessionLocal, engine, Base
import models
from security import get_password_hash

load_dotenv()
PASSWORD = os.getenv("DEMO_PASSWORD", "Demo@12345")

if os.getenv("RESET_CONFIRM") != "RESET":
    if input("This DELETES ALL DATA. Type RESET to continue: ") != "RESET":
        raise SystemExit("Cancelled.")

Base.metadata.drop_all(bind=engine)
Base.metadata.create_all(bind=engine)

db = SessionLocal()
users = [
    ("admin1", "admin1@gmail.com", "admin", "Admin One"),
    ("student1", "student1@gmail.com", "student", "Student One"),
    ("student2", "student2@gmail.com", "student", "Student Two"),
]
hashed = get_password_hash(PASSWORD)
for name, email, role, full in users:
    db.add(models.User(username=name, email=email, hashed_password=hashed, role=role, full_name=full))
db.commit()
db.close()

print("Done. Demo accounts (demo only):")
for name, email, role, _ in users:
    print(f"  {email}  /  {PASSWORD}  ({role})")
