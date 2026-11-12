# Student setup

These instructions cover the FCFG converter, KenLM training scripts, and the
existing speech decoder. Run repository commands from the `stringtruth` root
unless a step explicitly changes directory. A GPU is not required by these
scripts.

## What to install

| Task | Required software |
| --- | --- |
| Convert FCFG to CFG and run parsing checks | Python and NLTK |
| Prepare benchmark text | Bash, standard Unix text tools, and Perl |
| Train an n-gram model | KenLM command-line tools (`lmplz`, `build_binary`), C++ compiler, CMake, and build dependencies below |
| Decode recorded speech | Matching Torch/TorchAudio versions, Flashlight Text with KenLM support, Python KenLM, and SoundFile |
| Run the old n-gram sampling demo | Python KenLM |

Use macOS or Linux for the shell commands. On Windows, use an Ubuntu WSL2
terminal and follow the Ubuntu instructions. For speech decoding, Linux/WSL2
is the suggested environment; availability of Flashlight wheels varies by
platform. Grammar conversion and LM training do not require Torch.

## Python environment and grammar conversion

Use the dedicated `stringtruth` Conda environment for grammar conversion,
language model tools, and speech decoding. It pins Python 3.12 and the tested
Torch/TorchAudio 2.6 pair, and includes NLTK, Flashlight Text, Python KenLM,
SoundFile, and NumPy. Keep using `cl26-312` for Jupyter, Graphviz, and other
course notebook work; this setup does not change that environment.

```sh
git clone https://github.com/MatsRooth/stringtruth.git
cd stringtruth
conda env create -f environment.yml
conda activate stringtruth
python -m unittest discover -s incorporation -v
python incorporation/feature_cfg.py incorporation/grammar/ps6_grammar_25.fcfg \
  --types incorporation/grammar/ps6_grammar_25.types.json \
  -o /tmp/ps6_grammar_25.cfg
```

No NLTK corpus downloads are needed for the converter or its tests. Run
`conda activate stringtruth` when opening a new terminal for this project.
The environment was validated on macOS Apple Silicon; Flashlight binary wheel
availability varies by platform. The fallback installation details below are
for other environments and platforms.

## KenLM command-line tools

Install a C++ toolchain and build dependencies. On macOS, install Apple's
Command Line Tools (`xcode-select --install`), then use Homebrew:

```sh
brew install cmake boost eigen
```

On Ubuntu/WSL2:

```sh
sudo apt update
sudo apt install git python3.11 python3.11-venv build-essential cmake \
  libboost-system-dev libboost-thread-dev libboost-program-options-dev \
  libboost-test-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev perl
```

Python package names depend on your Ubuntu release; if 3.11 is unavailable,
install Python 3.11 using Conda instead. Build KenLM outside the repository:

```sh
mkdir -p "$HOME/src"
git clone https://github.com/kpu/kenlm.git "$HOME/src/kenlm"
cmake -S "$HOME/src/kenlm" -B "$HOME/src/kenlm/build"
cmake --build "$HOME/src/kenlm/build" --parallel 4
export PATH="$HOME/src/kenlm/build/bin:$PATH"
command -v lmplz
command -v build_binary
```

Add the `export PATH=...` line to your shell startup file to keep it in future
terminals. Alternatively set `LMPLZ` and `BUILD_BINARY` to the full paths of the
two executables. Installing Python's `kenlm` package alone does not provide the
trainer used by `script/train_lm.sh`.

Back at the `stringtruth` root, verify training without replacing the supplied
model:

```sh
bash script/train_lm.sh build/asr/lm_sentences.txt /tmp/stringtruth-check/model 3
ls /tmp/stringtruth-check/model.arpa /tmp/stringtruth-check/model.binary
```

See [language model instructions](script/LANGUAGE_MODEL.md) for generated
sentence input and decoder use. Implementing CFG sentence generation is part
of the project; it is not provided by the converter.

Build instructions are based on [KenLM's build documentation](https://github.com/kpu/kenlm/blob/master/BUILDING).

## Optional: speech recognition and decoding

The `stringtruth` environment already includes these Python dependencies.
The installation commands in this section are alternatives for manual setup.

Use a separate Python 3.11 environment if the course environment contains
incompatible Torch packages. The commands below target the existing decoder's
TorchAudio 2.6 API. Keep `torch` and `torchaudio` at matching versions; newer
TorchAudio releases may change or remove APIs used by this script.

On Linux/WSL2, install the CPU pair:

```sh
python -m pip install torch==2.6.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cpu
```

On macOS, use the same versions from the default pip index instead:

```sh
python -m pip install torch==2.6.0 torchaudio==2.6.0
```

Then install the remaining decoder dependencies in that same environment:

```sh
python -m pip install soundfile
python -m pip install 'git+https://github.com/kpu/kenlm.git'
python -m pip install flashlight-text
python -c 'import torch, torchaudio, kenlm, soundfile; from torchaudio.models.decoder import ctc_decoder; print(torch.__version__, torchaudio.__version__)'
```

If Flashlight has no suitable binary wheel, follow its [Python build
instructions](https://github.com/flashlight/text/tree/main/bindings/python),
including KenLM support. An import check alone does not verify that the decoder
can load an LM; run a recording through it as well:

```sh
python build/asr/script/decode_one.py path/to/recording.wav \
  --tokens build/asr/tokens.txt \
  --lexicon build/asr/lexicon.txt \
  --lm build/asr/stringtruth.binary
```

Supply an actual WAV recording. The first run downloads the pretrained
`WAV2VEC2_ASR_BASE_960H` acoustic model, so allow internet access and disk space
for its checkpoint. The script resamples audio to 16 kHz. Decoder inputs
(tokens, lexicon, and LM) are supplied in `build/asr/`.

See the official [TorchAudio compatibility table](https://docs.pytorch.org/audio/2.6.0/installation.html)
and [CTC decoder tutorial](https://docs.pytorch.org/audio/2.6.0/tutorials/asr_inference_with_ctc_decoder_tutorial.html),
and [Flashlight's installation instructions](https://github.com/flashlight/text#quickstart).
The decoder installation commands are guidance, not a newly validated platform
matrix; the converter tests and KenLM training were checked locally on macOS.

## Optional: old LM sampling demo

`build/asr/script/generate.py` samples from an n-gram model, rather than from a
CFG. It needs Python KenLM (installed above) and expects its input files in the
current directory:

```sh
cd build/asr
python script/generate.py
```
