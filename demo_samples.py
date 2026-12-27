"""Provenance and known classes for the bundled demonstration images."""

from dataclasses import dataclass
from pathlib import Path


DEMO_DIR = Path(__file__).resolve().parent / "assets" / "demo"
FEATURED_SAMPLE = "gan-portrait.jpg"


@dataclass(frozen=True)
class DemoSample:
    name: str
    label: str
    credit: str
    source_url: str


DEMO_SAMPLES = {
    FEATURED_SAMPLE: DemoSample(
        name="Chân dung tổng hợp GAN",
        label="Fake",
        credit="bod lnga klang / Wikimedia Commons",
        source_url="https://commons.wikimedia.org/wiki/File:GAN_deepfake_white_girl.jpg",
    ),
    "jessica-meir.jpg": DemoSample(
        name="Chân dung Jessica Meir",
        label="Real",
        credit="NASA/Bill Ingalls",
        source_url="https://commons.wikimedia.org/wiki/File:Jessica_Meir_(portrait_crop).jpg",
    ),
    "stylegan2-portrait.jpg": DemoSample(
        name="Chân dung StyleGAN2",
        label="Fake",
        credit="Datasciencearabic1 / StyleGAN2 (CC BY-SA 4.0)",
        source_url=(
            "https://commons.wikimedia.org/wiki/File:This_person_doesn%27t_exist_"
            "Imagined_by_a_GAN_(generative_adversarial_network)_StyleGAN2_(Dec_2019).jpg"
        ),
    ),
    "this-person-does-not-exist.jpg": DemoSample(
        name="This Person Does Not Exist",
        label="Fake",
        credit="This Person Does Not Exist / StyleGAN2",
        source_url="https://commons.wikimedia.org/wiki/File:This_Person_Does_Not_Exist_example.jpg",
    ),
}
