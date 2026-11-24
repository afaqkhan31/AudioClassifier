# Data (not stored in git)

Put raw downloads in `data/raw/` and generated clips in `data/processed/` (both git-ignored).

> **Important:** UrbanSound8K has *no speech class*. Its 10 classes are air_conditioner, car_horn,
> children_playing, dog_bark, drilling, engine_idling, gun_shot, jackhammer, siren, street_music.
> We therefore combine datasets:

| Our class | Sources |
|---|---|
| noise  | UrbanSound8K classes air_conditioner, car_horn, dog_bark, drilling, engine_idling, gun_shot, jackhammer, siren (exclude children_playing and street_music) |
| music  | GTZAN Music/Speech (music half) + UrbanSound8K street_music (+ optional MUSAN music) |
| speech | GTZAN Music/Speech (speech half) + LibriSpeech dev-clean (+ optional MUSAN speech) |

Download links
* UrbanSound8K (Kaggle, from the project brief): https://www.kaggle.com/datasets/chrisfilo/urbansound8k  (~6-7 GB)
* UrbanSound8K (Zenodo, no Kaggle account): https://zenodo.org/record/401395
* GTZAN Music/Speech: http://marsyas.info/index.html  (TFDS page: https://www.tensorflow.org/datasets/catalog/gtzan_music_speech, ~283 MiB)
* LibriSpeech dev-clean (337 MB): https://www.openslr.org/12/
* MUSAN (optional, 11 GB): https://www.openslr.org/17/

Licences: UrbanSound8K is CC BY-NC; cite Salamon, Jacoby and Bello (2014) in the report.

Split rule (prevents leakage): split by *source recording*, never by clip. UrbanSound8K: use its
`fold` column (train 1-8, val 9, test 10). Other datasets: split by file / speaker id (70/15/15).
