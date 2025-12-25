import sqlite3
import datetime

DB_NAME = "study_session.db"

def view_data():
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        
        print("\n=== STUDY SESSION HISTORY ===")
        print(f"{'ID':<4} | {'Type':<20} | {'Date':<10} | {'Duration':<10} | {'Top Emotion':<15}")
        print("-" * 75)
        
        # Get all sessions
        cursor.execute("SELECT session_id, session_type, start_time, end_time FROM sessions ORDER BY session_id DESC")
        sessions = cursor.fetchall()
        
        if not sessions:
            print("No sessions found.")
            return

        for sess in sessions:
            sid, stype, start, end = sess
            
            # Safe timestamp parsing
            try:
                if isinstance(start, str): s_dt = datetime.datetime.fromisoformat(start)
                else: s_dt = start
                
                if end:
                    if isinstance(end, str): e_dt = datetime.datetime.fromisoformat(end)
                    else: e_dt = end
                    duration = str(e_dt - s_dt).split('.')[0]
                else:
                    duration = "Active?"
                    
                date_str = s_dt.strftime("%Y-%m-%d")
            except Exception as e:
                date_str = "Error"
                duration = "Error"

            # Get Top Emotion for this session
            cursor.execute("""
                SELECT primary_emotion, COUNT(*) as cnt 
                FROM emotion_snapshots 
                WHERE session_id = ? 
                GROUP BY primary_emotion 
                ORDER BY cnt DESC 
                LIMIT 1
            """, (sid,))
            top_emo = cursor.fetchone()
            top_emo_str = f"{top_emo[0]}" if top_emo else "No Data"

            print(f"{sid:<4} | {stype[:18]:<20} | {date_str:<10} | {duration:<10} | {top_emo_str:<15}")
            
        print("-" * 75)
        print("Tip: Run this script anytime to see your past sessions.")

    except sqlite3.OperationalError:
        print(f"Error: Could not find '{DB_NAME}'. Make sure you are in the correct directory.")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    view_data()
