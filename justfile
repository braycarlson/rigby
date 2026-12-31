set shell := ["sh", "-c"]
set windows-shell := ["powershell.exe", "-c"]

bin := home_directory() / ".local/bin"
clip_cafe_digest := "3d7640cc411c61df051e2972376fa89713ac988063a50e417e2d378dd462a0ed"
clip_dance_digest := "64e627335e524550a66e4e438f9496e376dc4da9d7963794c5fa30502d4abf5a"
clip_desk_digest := "095e1354d7382b9b57ad8c36b4b21b2f4f474f0143af0405ee9fcc5421cef222"
clip_dim_digest := "e5781e27cc597302334596c475d9ee37f28fb2a2959405444403b46aeb044d40"
clip_hair_digest := "642109af0841690db6f283ed9b742d607f525b7170670b4dfc32aa573d5d81c9"
clip_shelves_digest := "ab32cef4c38f7caeb3dc7f960e969adee3375dddcb6a8a50d6b48cb09dbc95c8"
data := env("XDG_DATA_HOME", home_directory() / ".local/share")
deepfilternet_digest := "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"
depth_digest := "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
face_landmarker_digest := "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
gesture_recognizer_digest := "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482"
liveportrait_appearance_digest := "5279bb8654293dbdf327030b397f107237dd9212fb11dd75b83dfb635211ceb5"
liveportrait_generator_digest := "4780afc7909a9f84e24c01d73b31a555ef651521a1fe3b2429bd04534d992aee"
liveportrait_motion_digest := "251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5"
liveportrait_stitching_digest := "3652d5a3f95099141a56986aaddec92fadf0a73c87a20fac9a2c07c32b28b611"
liveportrait_warping_digest := "2f61a6f265fe344f14132364859a78bdbbc2068577170693da57fb96d636e282"
localvqe_digest := "b6e43138588a83bfe903ab5e143b4020b91c1e1629f5a575ac5855ff0003c731"
release := justfile_directory() / "zig-out/release"
rvm_digest := "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828"
segmenter_digest := "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
units := env("XDG_CONFIG_HOME", home_directory() / ".config") / "systemd/user"
voxlock_chunk_digest := "11093eda6001794ffa03cd018dc343b12848fc739a2f151e26530e0a66f9659a"
voxlock_enroll_digest := "81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29"
xvc_digest := "1ba0ca3187d2a6753a1529db18c5490e5cb20c8874dc067b92935ff39cfed687"

[doc('Add the Bench In and Bench Out loopback devices the benchmark uses, until the next reboot')]
bench-devices:
    -sudo v4l2loopback-ctl delete /dev/video20
    -sudo v4l2loopback-ctl delete /dev/video21
    sudo v4l2loopback-ctl add --name "Bench In" --exclusive-caps 1 --buffers 32 /dev/video20
    sudo v4l2loopback-ctl add --name "Bench Out" --exclusive-caps 1 --buffers 8 /dev/video21

[doc('Compile every artifact without running it')]
check:
    zig build check

[doc('Run the continuous integration pipeline')]
ci:
    zig build ci
    zig build test:unit test:model -Doptimize=safe

[doc('Download the stock clips into clips/ and verify their digests')]
clips:
    mkdir -p clips
    curl --fail --location --silent --show-error --output clips/cafe.mp4 https://videos.pexels.com/video-files/6209594/6209594-hd_1920_1080_25fps.mp4
    echo "{{ clip_cafe_digest }}  clips/cafe.mp4" | sha256sum --check
    curl --fail --location --silent --show-error --output clips/dance.mp4 https://videos.pexels.com/video-files/5703815/5703815-hd_1920_1080_25fps.mp4
    echo "{{ clip_dance_digest }}  clips/dance.mp4" | sha256sum --check
    curl --fail --location --silent --show-error --output clips/desk.mp4 https://videos.pexels.com/video-files/5941016/5941016-hd_1920_1080_25fps.mp4
    echo "{{ clip_desk_digest }}  clips/desk.mp4" | sha256sum --check
    curl --fail --location --silent --show-error --output clips/dim.mp4 https://videos.pexels.com/video-files/5281602/5281602-hd_1920_1080_30fps.mp4
    echo "{{ clip_dim_digest }}  clips/dim.mp4" | sha256sum --check
    curl --fail --location --silent --show-error --output clips/hair.mp4 https://videos.pexels.com/video-files/8027275/8027275-hd_1920_1080_25fps.mp4
    echo "{{ clip_hair_digest }}  clips/hair.mp4" | sha256sum --check
    curl --fail --location --silent --show-error --output clips/shelves.mp4 https://videos.pexels.com/video-files/4872862/4872862-hd_1920_1080_25fps.mp4
    echo "{{ clip_shelves_digest }}  clips/shelves.mp4" | sha256sum --check
    ffmpeg -v error -y -ss 7 -i clips/desk.mp4 -frames:v 1 -vf scale=1280:720 \
        -pix_fmt yuvj422p -q:v 3 clips/desk-720.jpg
    ffmpeg -v error -y -ss 7 -i clips/desk.mp4 -frames:v 1 \
        -pix_fmt yuvj422p -q:v 3 clips/desk-1080.jpg

[doc('Drive the real camera and loopback device: just device [filter]')]
device filter="":
    zig build test:device {{ if filter == "" { "" } else { "-Dtest-filter=" + filter } }}

[doc('Format build.zig and every source file')]
fmt:
    zig fmt build.zig src tools/test_runner.zig

[doc('Run a fuzzer: just fuzz <fuzzer> [seed] [events]')]
fuzz *arguments:
    zig build fuzz -- {{ arguments }}

[doc('Build a release, install it with its models and user service, and restart it')]
install:
    #!/bin/sh
    set -eu
    models_dir='{{ data }}/rigby/models'
    missing=0

    for path in \
        rvm_mobilenetv3_fp32.onnx \
        face_landmarker.task \
        gesture_recognizer.task \
        localvqe-v1.4-aec-200K-f32.gguf \
        depth_anything_v2_small.onnx \
        selfie_multiclass_256x256.tflite \
        voxlock/chunk.onnx \
        voxlock/enroll.onnx \
        liveportrait/appearance_feature_extractor.pth \
        liveportrait/motion_extractor.pth \
        liveportrait/spade_generator.pth \
        liveportrait/warping_module.pth \
        liveportrait/stitching_retargeting_module.pth \
        xvc.pt
    do
        if [ ! -f "$models_dir/$path" ]; then
            missing=1
            break
        fi
    done

    if [ ! -d "$models_dir/deepfilternet3" ] || [ "$missing" -eq 1 ]; then
        just models "$models_dir"
    fi

    zig build --release=safe --prefix '{{ release }}'
    install -D -m 755 '{{ release }}/bin/rigby' '{{ bin }}/rigby.new'
    mv -f '{{ bin }}/rigby.new' '{{ bin }}/rigby'
    install -D -m 644 contrib/rigby.service '{{ units }}/rigby.service'
    cp -R \
        '{{ release }}/share/applications' \
        '{{ release }}/share/icons' \
        '{{ release }}/share/licenses' \
        '{{ data }}/'
    touch '{{ data }}/icons/hicolor'
    systemctl --user daemon-reload
    systemctl --user enable rigby.service
    systemctl --user restart rigby.service
    sleep 2
    systemctl --user is-active rigby.service

[doc('Lint build.zig and every source file with tigerstyle-lsp')]
lint:
    tigerstyle-lsp check build.zig src tools --format concise

[default]
[doc('List every recipe')]
list:
    @just --list

[doc('Configure v4l2loopback for one camera named rigby at /dev/video10 and reload it')]
loopback:
    #!/bin/sh
    set -eu
    was_active=0

    if systemctl --user is-active --quiet rigby.service; then
        was_active=1
        systemctl --user stop rigby.service
    fi

    sudo rm -f /etc/modprobe.d/mirage-v4l2loopback.conf \
        /etc/modules-load.d/mirage-v4l2loopback.conf
    sudo install -D -m 644 contrib/modprobe.d/rigby-v4l2loopback.conf \
        /etc/modprobe.d/rigby-v4l2loopback.conf
    sudo install -D -m 644 contrib/modules-load.d/rigby-v4l2loopback.conf \
        /etc/modules-load.d/rigby-v4l2loopback.conf
    sudo modprobe -r v4l2loopback
    sudo modprobe v4l2loopback

    if [ "$was_active" -eq 1 ]; then
        systemctl --user start rigby.service
    fi

[doc('Verify the network weights and download any that differ: just models [directory]')]
models directory="models":
    #!/bin/sh
    set -eu
    directory={{ quote(directory) }}

    fetch() {
        target="$directory/$1"
        digest="$2"

        if [ -f "$target" ] && echo "$digest  $target" | sha256sum --check --status; then
            echo "$target: OK"
            return
        fi

        echo "$target: downloading"
        mkdir -p "$(dirname "$target")"
        curl --fail --location --silent --show-error --retry 5 --output "$target.part" "$3"

        if ! echo "$digest  $target.part" | sha256sum --check --quiet; then
            rm -f "$target.part"
            exit 1
        fi

        mv -f "$target.part" "$target"
        echo "$target: OK"
    }

    fetch rvm_mobilenetv3_fp32.onnx {{ rvm_digest }} https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx

    if [ -d "$directory/deepfilternet3" ]; then
        echo "$directory/deepfilternet3: present"
    else
        fetch DeepFilterNet3_onnx.tar.gz {{ deepfilternet_digest }} https://github.com/Rikorose/DeepFilterNet/raw/v0.5.6/models/DeepFilterNet3_onnx.tar.gz
        rm -rf "${directory:?}/deepfilternet3.part"
        mkdir "$directory/deepfilternet3.part"

        tar --extract --gzip --strip-components=2 --directory "$directory/deepfilternet3.part" \
            --file "$directory/DeepFilterNet3_onnx.tar.gz"

        mv "$directory/deepfilternet3.part" "$directory/deepfilternet3"
        rm "${directory:?}/DeepFilterNet3_onnx.tar.gz"
    fi

    fetch face_landmarker.task {{ face_landmarker_digest }} https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
    fetch gesture_recognizer.task {{ gesture_recognizer_digest }} https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
    fetch localvqe-v1.4-aec-200K-f32.gguf {{ localvqe_digest }} https://huggingface.co/LocalAI-io/LocalVQE/resolve/29ca38495cba9d6393a92a4dd890f28dd81f758d/localvqe-v1.4-aec-200K-f32.gguf
    fetch depth_anything_v2_small.onnx {{ depth_digest }} https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx
    fetch selfie_multiclass_256x256.tflite {{ segmenter_digest }} https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite
    fetch voxlock/chunk.onnx {{ voxlock_chunk_digest }} https://huggingface.co/arbazsiddiqui/voxlock/resolve/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2/chunk.onnx
    fetch voxlock/enroll.onnx {{ voxlock_enroll_digest }} https://huggingface.co/arbazsiddiqui/voxlock/resolve/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2/enroll.onnx
    fetch liveportrait/appearance_feature_extractor.pth {{ liveportrait_appearance_digest }} https://huggingface.co/KlingTeam/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models/appearance_feature_extractor.pth
    fetch liveportrait/motion_extractor.pth {{ liveportrait_motion_digest }} https://huggingface.co/KlingTeam/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models/motion_extractor.pth
    fetch liveportrait/spade_generator.pth {{ liveportrait_generator_digest }} https://huggingface.co/KlingTeam/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models/spade_generator.pth
    fetch liveportrait/warping_module.pth {{ liveportrait_warping_digest }} https://huggingface.co/KlingTeam/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models/warping_module.pth
    fetch liveportrait/stitching_retargeting_module.pth {{ liveportrait_stitching_digest }} https://huggingface.co/KlingTeam/LivePortrait/resolve/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/retargeting_models/stitching_retargeting_module.pth
    fetch xvc.pt {{ xvc_digest }} https://huggingface.co/chenxie95/X-VC/resolve/9e54747d8c4d1ef544b903e2300a4ba040dcc126/xvc.pt

[doc('Build and run the application')]
run:
    zig build run

[doc('Render the window states to PNG images in zig-out/snapshots')]
snapshot:
    zig build snapshot

[doc('Run every test suite and the format check')]
test:
    zig build test

[doc('Run the end to end tests against the fake backend: just test-fake [filter]')]
test-fake filter="":
    zig build test:fake {{ if filter == "" { "" } else { "-Dtest-filter=" + filter } }}

[doc('Run the Linux backend tests on a Linux host: just test-linux [filter]')]
test-linux filter="":
    zig build test:linux {{ if filter == "" { "" } else { "-Dtest-filter=" + filter } }}

[doc('Compare the networks with their reference outputs: just test-model [filter]')]
test-model filter="":
    zig build test:model {{ if filter == "" { "" } else { "-Dtest-filter=" + filter } }}

[doc('Run the unit tests and the tidy check: just test-unit [filter]')]
test-unit filter="":
    zig build test:unit {{ if filter == "" { "" } else { "-Dtest-filter=" + filter } }}
