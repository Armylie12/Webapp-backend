import sqlite3
import bcrypt

def create_first_admin():
    print("--- สร้างบัญชีผู้ดูแลระบบ (Admin) ---")
    db_name = "medical.db"
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()

    # 1. ตาราง Users
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            role TEXT DEFAULT 'admin',
            email TEXT,
            phone TEXT
        )
    ''')
    
    # 2. ตาราง Patients (✅ ต้องมี image เหมือนใน main.py)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            weight REAL,
            height REAL,
            hn TEXT,
            treatment_history TEXT,
            risk_level TEXT,
            image TEXT, 
            created_at TEXT
        )
    ''')

    username = input("ตั้งชื่อ Username: ")
    password = input("ตั้งรหัสผ่าน Password: ")
    
    hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

    try:
        cursor.execute("INSERT INTO users (username, password_hash, email, phone) VALUES (?, ?, ?, ?)", 
                      (username, hashed_password, "", ""))
        conn.commit()
        print(f"✅ สำเร็จ! ผู้ใช้ '{username}' ถูกสร้างแล้ว")
    except sqlite3.IntegrityError:
        print(f"❌ ผิดพลาด: ชื่อผู้ใช้ '{username}' มีอยู่ในระบบแล้ว")
    
    conn.close()

if __name__ == "__main__":
    create_first_admin()