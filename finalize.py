import time
import os
import subprocess
import sys

def monitor_and_finalize():
    targets = ["yolo11l", "yolo11l-seg"]
    completed = []
    print("Waiting for YOLO models to finish exporting...")
    
    start_time = time.time()
    while len(completed) < len(targets):
        for t in targets:
            if t in completed: continue
            if os.path.exists(f"{t}.engine"):
                s1 = os.path.getsize(f"{t}.engine")
                time.sleep(5)
                s2 = os.path.getsize(f"{t}.engine")
                
                if s1 == s2 and s1 > 10*1024*1024: # > 10MB
                    print(f"Detected {t}.engine. Generating video...")
                    subprocess.run(f"conda run -n rfdetr python setup_and_run.py --model {t}", shell=True)
                    completed.append(t)
        
        # Heartbeat
        elapsed = int(time.time() - start_time)
        if elapsed % 30 == 0:
            print(f"Waiting... ({elapsed}s elapsed)")
            sys.stdout.flush()
            
        time.sleep(5)
    print("All tasks completed!")

if __name__ == "__main__":
    monitor_and_finalize()
