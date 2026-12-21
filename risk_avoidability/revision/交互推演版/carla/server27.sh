#!/usr/bin/env bash
# This host has the UE4 binary, Engine and Content but no CarlaUE4.sh launcher.
# Start a private Town10HD_Opt world under an unprivileged user on a dedicated port.
set -euo pipefail
base=${CARLA_ROOT:-/opt/carla}
port=${PORT:-26850}
target=$(mktemp -d "${TMPDIR:-/tmp}"/pairf-ue4.XXXXXXXX)
echo "Temporary UE directory $target. Remove it when the server exits."
chmod 755 "$target"
cd "$target"
mkdir -p CarlaUE4/Binaries/Linux CarlaUE4/Saved home
cp "$base"/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4/Binaries/Linux/
cp -r "$base"/CarlaUE4/Config CarlaUE4/
ln -s "$base"/Engine Engine
ln -s "$base"/CarlaUE4/Plugins CarlaUE4/Plugins
ln -s "$base"/CarlaUE4/Content CarlaUE4/Content
echo '{"FileVersion":3,"EngineAssociation":"4.26","Modules":[{"Name":"CarlaUE4","Type":"Runtime","LoadingPhase":"Default"}],"Plugins":[{"Name":"Carla","Enabled":true}]}' >CarlaUE4/CarlaUE4.uproject
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.289"}}' >nv.json
chmod 700 home
run_as=()
if [[ $(id -u) -eq 0 ]]; then
    user=${CARLA_USER:-carla}
    chown -R "$user" home CarlaUE4/Saved CarlaUE4/Config
    run_as=(runuser -u "$user" --)
fi
exec "${run_as[@]}" env -i HOME="$target/home" XDG_RUNTIME_DIR="$target/home" \
  VK_ICD_FILENAMES="$target/nv.json" PATH=/usr/bin:/bin \
  ./CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping /Game/Carla/Maps/Town10HD_Opt \
  -carla-rpc-port="$port" -nosound -RenderOffScreen -quality-level=Epic -ResX=720 -ResY=480 \
  -stdout -FullStdOutLogOutput -unattended -norhithread -NoVSync -UseFixedTimeStep -FPS=20
