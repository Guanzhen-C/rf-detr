import time
import os
import subprocess

def wait_and_run():
    targets = ["yolo11l", "yolo11l-seg"]
    completed = []
    
    print("Monitoring for YOLO engines...")
    
    # 稍微给一点初始等待时间，防止刚创建文件就被读取
    time.sleep(5)
    
    while len(completed) < len(targets):
        # 检查进程是否还在运行，如果不在了但文件还没生成，那可能是失败了
        # 这里简化处理，只看文件
        
        all_done = True
        for target in targets:
            if target in completed:
                continue
            
            all_done = False
            engine_file = f"{target}.engine"
            if os.path.exists(engine_file):
                # 检查文件是否稳定
                size1 = os.path.getsize(engine_file)
                time.sleep(5)
                size2 = os.path.getsize(engine_file)
                
                if size1 == size2 and size1 > 10000000: # 大于 10MB
                    print(f"\n{target} engine ready (Size: {size1/1024/1024:.2f} MB). Running video generation...")
                    # 我们修改 setup_and_run.py 使其在 yolo 模式下跳过导出检查，直接使用存在的 engine
                    # 但目前的 setup_and_run.py 逻辑是：如果文件存在，就认为是现成的 engine
                    # 只要 export_yolo_if_needed 能找到当前目录下的文件即可。
                    # 修改后的 setup_and_run.py 会先检查当前目录。
                    subprocess.run(f"conda run -n rfdetr python setup_and_run.py --model {target}", shell=True)
                    completed.append(target)
                else:
                    print(f"Waiting for {target} to stabilize (Current size: {size1/1024/1024:.2f} MB)...")
            else:
                # print(f"Waiting for {engine_file}...")
                pass
        
        if not all_done:
            time.sleep(10)

if __name__ == "__main__":
    wait_and_run()
