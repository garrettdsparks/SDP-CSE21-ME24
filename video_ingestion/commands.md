# Navigate to repo root and switch to video-ingestion branch
cd ~/Documents/Senior\ Design/code
git checkout video-ingestion

# Create and activate a virtual environment (or use your existing conda env)
python -m venv .venv
source .venv/bin/activate          # Mac / Linux
# .venv\Scripts\Activate.ps1     # Windows PowerShell

# Install all required dependencies
pip install -r requirements.txt

# Ensure standard folders exist
mkdir -p models videos outputs
touch models/.gitkeep videos/.gitkeep

# Fetch latest teammate models/code from dev into video-ingestion
git fetch origin
git merge origin/dev

# Copy any new .pt weights from teammate folders into models/ (example)
# cp path/to/teammate_model.pt models/

# 1. Run on ALL videos inside videos/ (default)
python -m video_ingestion.ingest

# 2. Run on ONE specific video file
python -m video_ingestion.ingest --source videos/boiler_room_1.mp4

# 3. Run on MULTIPLE specific video files back-to-back
python -m video_ingestion.ingest --source videos/vid1.mp4 videos/vid2.mov

# 4. Run on LIVE webcam feed (0 = default camera)
python -m video_ingestion.ingest --source 0

# 5. Adjust frame sampling speed (--stride 1 = every frame, --stride 5 = faster)
python -m video_ingestion.ingest --source videos/boiler_room_1.mp4 --stride 5

# 6. Run without GUI popup window (batch mode, generates PDF & JSON only)
python -m video_ingestion.ingest --source videos/ --headless

# View generated PDF report and JSON findings (macOS)
open outputs/hsb_survey/

# Stage and push your video_ingestion package & models.json (videos/outputs stay ignored)
git add video_ingestion/ models/models.json models/.gitkeep videos/.gitkeep requirements.txt .gitignore
git commit -m "Add modular multi-model video ingestion service and PDF reporting"
git push -u origin video-ingestion