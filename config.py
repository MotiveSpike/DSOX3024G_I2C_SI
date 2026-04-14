from dataclasses import dataclass


@dataclass
class Config:
    scl_channel: int = 1
    sda_channel: int = 2
    default_vdd: float = 3.3
    default_i2c_mode: str = "standard"   # standard | fast | fast_plus
    auto_refresh_interval_s: int = 2
    waveform_points: int = 2000
