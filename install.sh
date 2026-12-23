#!/bin/sh
set -eu

readonly REPO="eggboy/mcpshare"
readonly BINARY_NAME="mcpshare"
# Keep in sync with requires-python in pyproject.toml
readonly PYTHON_REQUEST=">=3.11"
readonly UV_VERSION="0.14.0"
readonly UV_INSTALLER_SHA256="1cf969be5fcc047c827961e3d01261692caa370a456a3c422cdb1e8baed247f3"
readonly UV_INSTALL_URL="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-installer.sh"
readonly INSTALLER_URL="https://raw.githubusercontent.com/${REPO}/main/install.sh"
readonly ORIGINAL_PATH="${PATH:-}"
readonly MCPSHARE_REF="${MCPSHARE_REF:-main}"
if [ "${MCPSHARE_REF}" = "main" ]; then
  ARCHIVE_URL="https://github.com/${REPO}/archive/refs/heads/main.tar.gz"
else
  ARCHIVE_URL="https://github.com/${REPO}/archive/${MCPSHARE_REF}.tar.gz"
fi
readonly ARCHIVE_URL
readonly PACKAGE_SPEC="${BINARY_NAME} @ ${ARCHIVE_URL}"

OUT_GREEN=""
OUT_NC=""
ERR_RED=""
ERR_YELLOW=""
ERR_NC=""
UV_TMP_SCRIPT=""

setup_colors() {
  if [ -n "${NO_COLOR:-}" ] || [ "${TERM:-}" = "dumb" ]; then
    return 0
  fi
  if [ -t 1 ]; then
    OUT_GREEN=$(printf '\033[0;32m')
    OUT_NC=$(printf '\033[0m')
  fi
  if [ -t 2 ]; then
    ERR_RED=$(printf '\033[0;31m')
    ERR_YELLOW=$(printf '\033[0;33m')
    ERR_NC=$(printf '\033[0m')
  fi
}

info() {
  printf '%s%s%s\n' "${OUT_GREEN}" "${1}" "${OUT_NC}"
}

warn() {
  printf '%s%s%s\n' "${ERR_YELLOW}" "${1}" "${ERR_NC}" >&2
}

error() {
  printf '%s%s%s\n' "${ERR_RED}" "${1}" "${ERR_NC}" >&2
  if [ -n "${2:-}" ]; then
    printf '%s\n' "${2}" >&2
  fi
  exit 1
}

usage() {
  cat <<EOF
Install ${BINARY_NAME} on macOS and Linux via uv.

Usage:
  curl -fsSL ${INSTALLER_URL} | sh
  curl -fsSL ${INSTALLER_URL} | sh -s -- [OPTIONS]
  sh install.sh [OPTIONS]

Options:
  -h, --help    Show this help message and exit

Environment variables:
  MCPSHARE_REF       Git ref (branch, tag, or commit SHA) to install (default: main)
  UV_INSTALL_DIR     Override uv binary install directory
  UV_TOOL_DIR        Override uv tool environment directory
  UV_TOOL_BIN_DIR    Override uv tool executable directory
  XDG_BIN_HOME       Fallback uv binary directory
  XDG_DATA_HOME      Used for XDG_DATA_HOME/../bin uv fallback
  TMPDIR             Temporary directory for the uv installer script
  NO_COLOR           Disable color output when non-empty
  TERM               Disable color output when set to dumb

Examples:
  curl -fsSL ${INSTALLER_URL} | sh
  curl -fsSL ${INSTALLER_URL} | MCPSHARE_REF=<tag-or-sha> sh
  MCPSHARE_REF=<tag-or-sha> sh install.sh
  curl -fsSL ${INSTALLER_URL} | sh -s -- --help

Note: MCPSHARE_REF defaults to main because no release tags exist yet.
When uv is missing, this script installs pinned uv ${UV_VERSION} from
GitHub Releases and verifies its SHA-256 checksum.

Repository: https://github.com/${REPO}
EOF
}

usage_error() {
  printf '%s%s%s\n' "${ERR_RED}" "${1}" "${ERR_NC}" >&2
  printf 'Run with --help for usage.\n' >&2
  exit 2
}

cleanup_uv_script() {
  if [ -n "${UV_TMP_SCRIPT:-}" ]; then
    rm -f -- "${UV_TMP_SCRIPT}"
    UV_TMP_SCRIPT=""
  fi
}

on_interrupt() {
  cleanup_uv_script
  if [ -t 2 ]; then
    printf '\n' >&2
  fi
  printf '%sInterrupted.%s\n' "${ERR_YELLOW}" "${ERR_NC}" >&2
  exit 130
}

validate_ref() {
  case "${MCPSHARE_REF}" in
    /*|*/|*..*|*[[:space:]]*|*\?*|*\#*)
      error "Invalid MCPSHARE_REF: ${MCPSHARE_REF}." \
        "Use a branch name, tag, or commit SHA without leading/trailing '/', '..', whitespace, '?', or '#'."
      ;;
  esac
}

detect_os() {
  OS=$(uname -s)
  case "${OS}" in
    Darwin|Linux) ;;
    CYGWIN*|MSYS*|MINGW*)
      error "Unsupported OS: ${OS}." \
        "Run this installer in WSL, or install uv and run: uv tool install \"${PACKAGE_SPEC}\""
      ;;
    *)
      error "Unsupported OS: ${OS}." \
        "Install ${BINARY_NAME} on macOS or Linux."
      ;;
  esac
}

require_curl() {
  if ! command -v curl >/dev/null 2>&1; then
    error "curl is required to install ${BINARY_NAME}." \
      "Install curl (for example: brew install curl, apt-get install curl, apk add curl, or dnf install curl) and re-run."
  fi
}

prepend_path() {
  if [ -n "${PATH}" ]; then
    PATH="${1}:${PATH}"
  else
    PATH="${1}"
  fi
  export PATH
}

add_uv_dir_to_path() {
  for _uv_dir in \
    "${UV_INSTALL_DIR:-}" \
    "${UV_INSTALL_DIR:+${UV_INSTALL_DIR}/bin}" \
    "${XDG_BIN_HOME:-}" \
    "${XDG_DATA_HOME:+${XDG_DATA_HOME}/../bin}" \
    "${HOME:+${HOME}/.local/bin}"
  do
    if [ -n "${_uv_dir}" ] && [ -x "${_uv_dir}/uv" ]; then
      prepend_path "${_uv_dir}"
      return 0
    fi
  done
  return 1
}

verify_uv_installer_checksum() {
  if command -v sha256sum >/dev/null 2>&1; then
    _sum_line=$(sha256sum -- "${UV_TMP_SCRIPT}") || error \
      "Failed to compute SHA-256 checksum for uv installer." \
      "Check permissions on ${UV_TMP_SCRIPT} and re-run."
  elif command -v shasum >/dev/null 2>&1; then
    _sum_line=$(shasum -a 256 -- "${UV_TMP_SCRIPT}") || error \
      "Failed to compute SHA-256 checksum for uv installer." \
      "Check permissions on ${UV_TMP_SCRIPT} and re-run."
  else
    error "Cannot verify uv installer: neither sha256sum nor shasum was found." \
      "Install sha256sum or shasum, or install uv manually from https://docs.astral.sh/uv/getting-started/installation/ and re-run."
  fi

  _actual_sha256=${_sum_line%%[[:space:]]*}
  if [ "${_actual_sha256}" != "${UV_INSTALLER_SHA256}" ]; then
    error "SHA-256 checksum mismatch for uv installer (${UV_VERSION})." \
      "Expected ${UV_INSTALLER_SHA256}, got ${_actual_sha256}. Check your network or proxy settings and re-run."
  fi
}

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    return 0
  fi

  if add_uv_dir_to_path && command -v uv >/dev/null 2>&1; then
    return 0
  fi

  require_curl

  info "uv not found; installing uv..."

  _tmp_base=${TMPDIR:-/tmp}
  _tmp_base=${_tmp_base%/}
  UV_TMP_SCRIPT=$(mktemp "${_tmp_base}/uv-install.XXXXXX") || error \
    "Failed to create temporary file for uv installer." \
    "Check permissions on ${_tmp_base:-/} or set TMPDIR to a writable directory, then re-run."

  if ! curl -fsSL --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 120 --retry 2 "${UV_INSTALL_URL}" -o "${UV_TMP_SCRIPT}"; then
    error "Failed to download uv installer from ${UV_INSTALL_URL}." \
      "Check your network connection or proxy settings, then re-run."
  fi

  verify_uv_installer_checksum

  if ! UV_NO_MODIFY_PATH=1 sh "${UV_TMP_SCRIPT}" </dev/null; then
    error "Failed to install uv." \
      "Check the output above and your network, proxy, or write permissions, then re-run (or install uv manually from https://docs.astral.sh/uv/getting-started/installation/)."
  fi

  cleanup_uv_script

  if ! command -v uv >/dev/null 2>&1; then
    add_uv_dir_to_path || true
  fi

  if ! command -v uv >/dev/null 2>&1; then
    error "uv was installed, but the 'uv' executable could not be found on PATH." \
      "Check the install directory (for example ${UV_INSTALL_DIR:-${HOME:-~}/.local/bin}) or add it to PATH, then re-run."
  fi
}

install_mcpshare() {
  info "Installing ${BINARY_NAME} from ${ARCHIVE_URL}..."
  if ! uv tool install --force --reinstall --python "${PYTHON_REQUEST}" "${PACKAGE_SPEC}" </dev/null; then
    error "Failed to install ${BINARY_NAME} with uv." \
      "Check your network connection or proxy settings (and ensure Python ${PYTHON_REQUEST} is available if UV_PYTHON_DOWNLOADS=never), then re-run."
  fi
}

normalize_path() {
  case "${1}" in
    */*) ;;
    *)
      printf '%s\n' "${1}"
      return 0
      ;;
  esac
  _np_dir=$(dirname -- "${1}")
  _np_base=$(basename -- "${1}")
  if _np_real_dir=$(cd -P -- "${_np_dir}" 2>/dev/null && pwd -P); then
    if [ "${_np_real_dir}" = "/" ]; then
      printf '/%s\n' "${_np_base}"
    else
      printf '%s/%s\n' "${_np_real_dir}" "${_np_base}"
    fi
  else
    printf '%s\n' "${1}"
  fi
}

verify() {
  TOOL_BIN_DIR=$(uv tool dir --bin) || error \
    "Failed to determine uv tool bin directory." \
    "Verify 'uv tool dir --bin' works and check your UV_TOOL_BIN_DIR setting, then re-run."
  if [ "${TOOL_BIN_DIR}" != "/" ]; then
    TOOL_BIN_DIR=${TOOL_BIN_DIR%/}
  fi
  if [ "${TOOL_BIN_DIR}" = "/" ]; then
    INSTALLED_BIN="/${BINARY_NAME}"
  else
    INSTALLED_BIN="${TOOL_BIN_DIR}/${BINARY_NAME}"
  fi

  if [ ! -x "${INSTALLED_BIN}" ]; then
    error "Installation completed, but ${INSTALLED_BIN} was not found." \
      "Check UV_TOOL_BIN_DIR (${TOOL_BIN_DIR}) and re-run the installer."
  fi

  VERSION_OUTPUT=$("${INSTALLED_BIN}" version) || error \
    "Installed ${BINARY_NAME} at ${INSTALLED_BIN} failed to run." \
    "Check the output above and run '${INSTALLED_BIN} version' to inspect the error."

  info ""
  info "Successfully installed ${BINARY_NAME} to ${INSTALLED_BIN}"
  info ""
  printf '%s\n' "${VERSION_OUTPUT}"

  ACTIVE_BINARY=$(PATH=${ORIGINAL_PATH}; command -v "${BINARY_NAME}" 2>/dev/null || true)
  NORM_INSTALLED_BIN=$(normalize_path "${INSTALLED_BIN}")
  NORM_ACTIVE_BINARY=""
  if [ -n "${ACTIVE_BINARY}" ]; then
    NORM_ACTIVE_BINARY=$(normalize_path "${ACTIVE_BINARY}")
  fi
  if [ "${NORM_ACTIVE_BINARY}" != "${NORM_INSTALLED_BIN}" ]; then
    info ""
    if [ -n "${ACTIVE_BINARY}" ]; then
      warn "${ACTIVE_BINARY} takes precedence over the newly installed binary."
    else
      warn "Installed, but '${BINARY_NAME}' is not in PATH."
    fi
    info "Use the new installation in this terminal:"
    printf '  export PATH="%s:%s"\n' "${TOOL_BIN_DIR}" "\$PATH"
    info "Add that line to your shell config (e.g., ~/.zshrc or ~/.bashrc) for future terminals."
  fi

  info ""
  info "Get started:"
  info "  mcpshare init"
  info "  mcpshare --help"
  info ""
  info "Update:"
  info "  curl -fsSL ${INSTALLER_URL} | sh"
  info ""
  info "Uninstall:"
  info "  uv tool uninstall ${BINARY_NAME}"
  info "  Note: uv and any uv-managed Python (~125 MB) stay installed."
  info "  To remove them if unused: https://docs.astral.sh/uv/getting-started/installation/#uninstallation"
}

main() {
  setup_colors

  while [ "$#" -gt 0 ]; do
    case "$1" in
      -h|--help)
        usage
        exit 0
        ;;
      --)
        shift
        break
        ;;
      -*)
        usage_error "Unknown option: ${1}"
        ;;
      *)
        usage_error "Unexpected argument: ${1}"
        ;;
    esac
  done
  if [ "$#" -gt 0 ]; then
    usage_error "Unexpected argument: ${1}"
  fi

  validate_ref

  trap cleanup_uv_script EXIT
  trap on_interrupt INT
  trap 'cleanup_uv_script; exit 143' TERM
  trap 'cleanup_uv_script; exit 129' HUP

  info "Installing ${BINARY_NAME}..."
  info ""

  detect_os
  ensure_uv
  install_mcpshare
  verify
}

if [ "$#" -gt 0 ]; then
  main "$@"
else
  main
fi
