FROM alpine:3.21

# The image for the commands a model runs (`serve`, POST /api/sandbox/setup). Keep the package list small.
# openpyxl lets the model write real .xlsx workbooks. A change here needs a new tag in `sandbox::DEFAULT_IMAGE`.
RUN apk add --no-cache bash coreutils findutils grep sed gawk git make build-base jq zip unzip python3 py3-pip py3-pytest py3-openpyxl nodejs npm rust cargo
USER 65534:65534
WORKDIR /workspace
