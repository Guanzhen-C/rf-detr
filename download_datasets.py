import os
import subprocess
import time

def run_command(command):
    print(f"Executing: {command}")
    try:
        subprocess.run(command, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error downloading: {e}")

def download_osdar23_sample():
    """
    Downloads a sample sequence from the OSDaR23 dataset.
    Sequence: 3_fire_site_3.1 (Multisensor data)
    """
    url = "https://download.data.fid-move.de/dzsf/osdar23/3_fire_site_3.1.zip"
    dest_dir = "datasets/OSDaR23"
    dest_file = os.path.join(dest_dir, "3_fire_site_3.1.zip")
    
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
        
    print("\n>>> Downloading OSDaR23 Sample (3_fire_site_3.1)...")
    print(f"URL: {url}")
    print("This may take a while (approx 1-2 GB)...")
    
    # Use wget with continue flag
    cmd = f"wget -c -P {dest_dir} {url}"
    run_command(cmd)
    
    # Unzip
    if os.path.exists(dest_file):
        print(f"Unzipping {dest_file}...")
        cmd_unzip = f"unzip -o {dest_file} -d {dest_dir}"
        run_command(cmd_unzip)
        print("OSDaR23 Sample Ready.")
    else:
        print("Download failed.")

def print_instructions_railsem19():
    print("\n" + "="*50)
    print(">>> RailSem19 Dataset Instructions")
    print("="*50)
    print("This dataset requires a WildDash account.")
    print("1. Go to: https://wilddash.cc/railsem19")
    print("2. Register/Login.")
    print("3. Download 'rs19_val.zip' or the full set.")
    print("4. Place it in: ./datasets/RailSem19/")

def print_instructions_synrailobs():
    print("\n" + "="*50)
    print(">>> SynRailObs Dataset Instructions")
    print("="*50)
    print("This dataset is hosted on Kaggle.")
    print("1. Go to: https://www.kaggle.com/datasets/qiushi910/synrailobs")
    print("2. Download the archive.")
    print("3. Unzip into: ./datasets/SynRailObs/")
    print("\nAlternatively, if you have kaggle API set up:")
    print("  kaggle datasets download -d qiushi910/synrailobs -p ./datasets/SynRailObs")
    print("  unzip ./datasets/SynRailObs/synrailobs.zip -d ./datasets/SynRailObs")

if __name__ == "__main__":
    # 1. Download OSDaR23 Sample (Directly accessible)
    download_osdar23_sample()
    
    # 2. Print instructions for restricted datasets
    print_instructions_railsem19()
    print_instructions_synrailobs()
