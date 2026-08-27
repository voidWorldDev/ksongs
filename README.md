ffmpeg
python -m pip show bgutil-ytdlp-pot-provider
pip install essentia-tensorflow

wget https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb
wget https://essentia.upf.edu/models/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.pb

mkdir -p models

wget https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx \
-O models/discogs-effnet-bsdynamic-1.onnx

wget https://essentia.upf.edu/models/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.onnx \
-O models/mtg_jamendo_moodtheme-discogs-effnet-1.onnx
