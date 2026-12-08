"""Frontend libretro minimo para o core snes9x, controlado por Python.

Roda o emulador sem janela, quadro a quadro, e expoe o que um agente de RL precisa:
tela, RAM do SNES, controles dos dois jogadores e save states em memoria.

O core guarda o estado em variaveis globais, entao so pode haver UM emulador por
processo. Para varias partidas em paralelo, use um processo por ambiente.
"""

from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RL_ROOT = Path(__file__).resolve().parents[1]


def _default_core() -> Path:
    """Core ja compilado para a plataforma atual (pode ser trocado pela variavel SNESRL_CORE)."""
    if sys.platform.startswith("linux"):
        return RL_ROOT / "bin" / "linux-x64" / "snes9x_libretro.so"
    return REPO_ROOT / "libretro" / "x64" / "libretro Release" / "snes9x_libretro.dll"


DEFAULT_CORE = _default_core()

# --- Constantes da API libretro (libretro/libretro.h) ---------------------------------
_EXPERIMENTAL = 0x10000
ENV_GET_CAN_DUPE = 3
ENV_GET_SYSTEM_DIRECTORY = 9
ENV_SET_PIXEL_FORMAT = 10
ENV_GET_VARIABLE = 15
ENV_GET_VARIABLE_UPDATE = 17
ENV_GET_LOG_INTERFACE = 27
ENV_GET_SAVE_DIRECTORY = 31
ENV_GET_AUDIO_VIDEO_ENABLE = 47 | _EXPERIMENTAL

PIXEL_FORMAT_0RGB1555 = 0
PIXEL_FORMAT_XRGB8888 = 1
PIXEL_FORMAT_RGB565 = 2

DEVICE_JOYPAD = 1
MEMORY_SAVE_RAM = 0
MEMORY_SYSTEM_RAM = 2
MEMORY_VIDEO_RAM = 3

# Botoes do controle do SNES, na numeracao do libretro (RETRO_DEVICE_ID_JOYPAD_*).
BUTTONS = ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")
BUTTON_BIT = {name: i for i, name in enumerate(BUTTONS)}


def buttons_mask(*names: str) -> int:
    """Converte nomes de botoes ('A', 'LEFT', ...) na mascara de bits usada por step()."""
    mask = 0
    for n in names:
        mask |= 1 << BUTTON_BIT[n.upper()]
    return mask


def mask_names(mask: int) -> list[str]:
    return [n for n, b in BUTTON_BIT.items() if mask >> b & 1]


# --- Estruturas e callbacks ------------------------------------------------------------
class _GameInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p), ("size", C.c_size_t), ("meta", C.c_char_p)]


class _Geometry(C.Structure):
    _fields_ = [
        ("base_width", C.c_uint), ("base_height", C.c_uint),
        ("max_width", C.c_uint), ("max_height", C.c_uint), ("aspect_ratio", C.c_float),
    ]


class _Timing(C.Structure):
    _fields_ = [("fps", C.c_double), ("sample_rate", C.c_double)]


class _AvInfo(C.Structure):
    _fields_ = [("geometry", _Geometry), ("timing", _Timing)]


class _Variable(C.Structure):
    _fields_ = [("key", C.c_char_p), ("value", C.c_char_p)]


_ENV_CB = C.CFUNCTYPE(C.c_bool, C.c_uint, C.c_void_p)
_VIDEO_CB = C.CFUNCTYPE(None, C.c_void_p, C.c_uint, C.c_uint, C.c_size_t)
_AUDIO_CB = C.CFUNCTYPE(None, C.c_int16, C.c_int16)
_AUDIO_BATCH_CB = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_size_t)
_POLL_CB = C.CFUNCTYPE(None)
_STATE_CB = C.CFUNCTYPE(C.c_int16, C.c_uint, C.c_uint, C.c_uint, C.c_uint)
# printf variadico: no Windows x64 e no Linux x86-64 os argumentos extras sao ignorados com seguranca.
_LOG_CB = C.CFUNCTYPE(None, C.c_int, C.c_char_p)


class _LogCallback(C.Structure):
    _fields_ = [("log", _LOG_CB)]


# Opcoes do core: imagem sempre com 224 linhas, sem filtros e sem RAM aleatoria
# (deixa a emulacao deterministica).
DEFAULT_OPTIONS = {
    "snes9x_overscan": "enabled",
    "snes9x_randomize_memory": "disabled",
    "snes9x_blargg": "disabled",
    "snes9x_hires_blend": "disabled",
    "snes9x_up_down_allowed": "disabled",
    "snes9x_reduce_sprite_flicker": "disabled",
}

_loaded_in_process = False


class SnesCore:
    """Um emulador SNES sem janela.

    Uso basico:
        core = SnesCore("jogo.sfc")
        core.step(buttons_mask("A", "RIGHT"), frames=4)
        img = core.frame_rgb()          # (224, 256, 3) uint8
        ram = core.ram                  # 128 KiB de WRAM (visao ao vivo)
        s = core.save_state(); core.load_state(s)
    """

    def __init__(self, rom_path: str | os.PathLike, core_path: str | os.PathLike | None = None,
                 options: dict[str, str] | None = None, verbose: bool = False):
        global _loaded_in_process
        if _loaded_in_process:
            raise RuntimeError("Ja existe um SnesCore neste processo; o core so permite um por processo.")

        self.verbose = verbose
        self._options = {k.encode(): v.encode() for k, v in {**DEFAULT_OPTIONS, **(options or {})}.items()}
        self._pads = [0, 0]                 # mascara de botoes por porta
        self._render = True                 # se o proximo quadro deve ser desenhado
        self._pixel_format = PIXEL_FORMAT_0RGB1555
        self._frame_raw: np.ndarray | None = None   # ultimo quadro, uint16 (h, w)
        self.frame_count = 0

        core_path = Path(core_path or os.environ.get("SNESRL_CORE", DEFAULT_CORE))
        self._sysdir = C.create_string_buffer(str(Path(rom_path).resolve().parent).encode())
        self._lib = C.CDLL(str(core_path))
        _loaded_in_process = True
        self._declare()

        # Os callbacks precisam ficar referenciados enquanto o core existir.
        self._cb_env = _ENV_CB(self._environment)
        self._cb_video = _VIDEO_CB(self._video_refresh)
        self._cb_audio = _AUDIO_CB(lambda l, r: None)
        self._cb_audio_batch = _AUDIO_BATCH_CB(lambda data, frames: frames)
        self._cb_poll = _POLL_CB(lambda: None)
        self._cb_state = _STATE_CB(self._input_state)
        self._cb_log = _LOG_CB(self._log)

        lib = self._lib
        lib.retro_set_environment(self._cb_env)
        lib.retro_set_video_refresh(self._cb_video)
        lib.retro_set_audio_sample(self._cb_audio)
        lib.retro_set_audio_sample_batch(self._cb_audio_batch)
        lib.retro_set_input_poll(self._cb_poll)
        lib.retro_set_input_state(self._cb_state)
        lib.retro_init()

        self._rom = Path(rom_path).read_bytes()
        self._rom_buf = C.create_string_buffer(self._rom, len(self._rom))
        info = _GameInfo(str(Path(rom_path).resolve()).encode(), C.cast(self._rom_buf, C.c_void_p), len(self._rom), None)
        if not lib.retro_load_game(C.byref(info)):
            raise RuntimeError(f"O core nao conseguiu carregar a ROM {rom_path}")
        for port in (0, 1):
            lib.retro_set_controller_port_device(port, DEVICE_JOYPAD)

        av = _AvInfo()
        lib.retro_get_system_av_info(C.byref(av))
        self.fps = av.timing.fps
        self.width = av.geometry.base_width
        self.height = av.geometry.base_height

        ram_ptr = lib.retro_get_memory_data(MEMORY_SYSTEM_RAM)
        ram_size = lib.retro_get_memory_size(MEMORY_SYSTEM_RAM)
        self._ram = np.ctypeslib.as_array(C.cast(ram_ptr, C.POINTER(C.c_uint8)), shape=(ram_size,))

    # --- declaracoes de tipos das funcoes do core ---
    def _declare(self):
        lib = self._lib
        for name in ("retro_set_environment", "retro_set_video_refresh", "retro_set_audio_sample",
                     "retro_set_audio_sample_batch", "retro_set_input_poll", "retro_set_input_state"):
            getattr(lib, name).restype = None
        lib.retro_init.restype = None
        lib.retro_deinit.restype = None
        lib.retro_run.restype = None
        lib.retro_reset.restype = None
        lib.retro_load_game.argtypes = [C.POINTER(_GameInfo)]
        lib.retro_load_game.restype = C.c_bool
        lib.retro_unload_game.restype = None
        lib.retro_get_system_av_info.argtypes = [C.POINTER(_AvInfo)]
        lib.retro_get_system_av_info.restype = None
        lib.retro_set_controller_port_device.argtypes = [C.c_uint, C.c_uint]
        lib.retro_set_controller_port_device.restype = None
        lib.retro_serialize_size.restype = C.c_size_t
        lib.retro_serialize.argtypes = [C.c_void_p, C.c_size_t]
        lib.retro_serialize.restype = C.c_bool
        lib.retro_unserialize.argtypes = [C.c_void_p, C.c_size_t]
        lib.retro_unserialize.restype = C.c_bool
        lib.retro_get_memory_data.argtypes = [C.c_uint]
        lib.retro_get_memory_data.restype = C.c_void_p
        lib.retro_get_memory_size.argtypes = [C.c_uint]
        lib.retro_get_memory_size.restype = C.c_size_t

    # --- callbacks chamados pelo core ---
    def _environment(self, cmd: int, data: int) -> bool:
        if cmd == ENV_GET_CAN_DUPE:
            C.cast(data, C.POINTER(C.c_bool))[0] = True
            return True
        if cmd in (ENV_GET_SYSTEM_DIRECTORY, ENV_GET_SAVE_DIRECTORY):
            C.cast(data, C.POINTER(C.c_void_p))[0] = C.cast(self._sysdir, C.c_void_p).value
            return True
        if cmd == ENV_SET_PIXEL_FORMAT:
            fmt = C.cast(data, C.POINTER(C.c_int))[0]
            if fmt not in (PIXEL_FORMAT_RGB565, PIXEL_FORMAT_0RGB1555):
                return False
            self._pixel_format = fmt
            return True
        if cmd == ENV_GET_VARIABLE:
            var = C.cast(data, C.POINTER(_Variable))[0]
            value = self._options.get(var.key)
            if value is None:
                return False
            C.cast(data, C.POINTER(_Variable))[0].value = value
            return True
        if cmd == ENV_GET_VARIABLE_UPDATE:
            C.cast(data, C.POINTER(C.c_bool))[0] = False
            return True
        if cmd == ENV_GET_LOG_INTERFACE:
            C.cast(data, C.POINTER(_LogCallback))[0].log = self._cb_log
            return True
        if cmd == ENV_GET_AUDIO_VIDEO_ENABLE:
            # bit 0 = video, bit 1 = audio. Audio sempre desligado; video so quando pedido.
            C.cast(data, C.POINTER(C.c_int))[0] = 1 if self._render else 0
            return True
        return False

    def _video_refresh(self, data: int, width: int, height: int, pitch: int) -> None:
        if not data:  # quadro repetido / nao desenhado
            return
        stride = pitch // 2
        buf = np.ctypeslib.as_array(C.cast(data, C.POINTER(C.c_uint16)), shape=(height, stride))
        self._frame_raw = buf[:, :width].copy()

    def _input_state(self, port: int, device: int, index: int, button: int) -> int:
        if port > 1 or device != DEVICE_JOYPAD or button > 11:
            return 0
        return (self._pads[port] >> button) & 1

    def _log(self, level: int, fmt: bytes) -> None:
        if self.verbose or level >= 2:  # 2 = WARN, 3 = ERROR
            print(f"[snes9x:{level}] {fmt.decode(errors='replace').rstrip()}")

    # --- API publica ---
    def set_buttons(self, p1: int = 0, p2: int = 0) -> None:
        """Define os botoes apertados nos controles 1 e 2 (mascaras de buttons_mask)."""
        self._pads[0] = int(p1)
        self._pads[1] = int(p2)

    def run_frame(self, render: bool = True) -> None:
        """Avanca um quadro (1/60 s de jogo) com os botoes atuais."""
        self._render = render
        self._lib.retro_run()
        self.frame_count += 1

    def step(self, p1: int = 0, frames: int = 1, p2: int = 0, render: bool = True) -> None:
        """Segura os botoes por `frames` quadros. So desenha o ultimo (mais rapido)."""
        self.set_buttons(p1, p2)
        for i in range(frames):
            self.run_frame(render=render and i == frames - 1)

    def frame_rgb(self) -> np.ndarray:
        """Ultimo quadro desenhado como RGB uint8 (altura, largura, 3)."""
        if self._frame_raw is None:
            raise RuntimeError("Nenhum quadro desenhado ainda.")
        px = self._frame_raw.astype(np.uint32)
        if self._pixel_format == PIXEL_FORMAT_RGB565:
            r, g, b = (px >> 11) & 0x1F, (px >> 5) & 0x3F, px & 0x1F
            rgb = np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], axis=-1)
        else:  # 0RGB1555
            r, g, b = (px >> 10) & 0x1F, (px >> 5) & 0x1F, px & 0x1F
            rgb = np.stack([(r << 3) | (r >> 2), (g << 3) | (g >> 2), (b << 3) | (b >> 2)], axis=-1)
        return rgb.astype(np.uint8)

    @property
    def ram(self) -> np.ndarray:
        """WRAM do SNES (128 KiB, enderecos $7E0000-$7FFFFF). Visao ao vivo: copie se for guardar."""
        return self._ram

    def save_state(self) -> bytes:
        size = self._lib.retro_serialize_size()
        buf = C.create_string_buffer(size)
        if not self._lib.retro_serialize(buf, size):
            raise RuntimeError("retro_serialize falhou")
        return buf.raw

    def load_state(self, state: bytes) -> None:
        buf = C.create_string_buffer(state, len(state))
        if not self._lib.retro_unserialize(buf, len(state)):
            raise RuntimeError("retro_unserialize falhou")

    def save_state_file(self, path: str | os.PathLike) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(self.save_state())

    def load_state_file(self, path: str | os.PathLike) -> None:
        self.load_state(Path(path).read_bytes())

    def reset(self) -> None:
        """Reset do console (como apertar RESET no SNES)."""
        self._lib.retro_reset()

    def close(self) -> None:
        global _loaded_in_process
        if self._lib is not None:
            self._lib.retro_unload_game()
            self._lib.retro_deinit()
            self._lib = None
            _loaded_in_process = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
