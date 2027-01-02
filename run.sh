#!/bin/bash
# Convenience script for Basketball Highlight Reel Generator
# Usage: bash run.sh input_videos/game.mp4 [options]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ $# -eq 0 ]; then
    echo "Usage: bash run.sh <video_path_or_youtube_url> [extra_args]"
    echo ""
    echo "Examples:"
    echo "  bash run.sh input_videos/game.mp4"
    echo '  bash run.sh "https://www.youtube.com/watch?v=XXXXXXXXXXX"'
    echo "  bash run.sh input_videos/game.mp4 --frame-skip 5"
    echo "  bash run.sh input_videos/game.mp4 --model yolov8m.pt --duration 90"
    exit 1
fi

VIDEO_PATH="$1"
shift

source venv/bin/activate
python src/basketball_highlights.py --input "$VIDEO_PATH" "$@"