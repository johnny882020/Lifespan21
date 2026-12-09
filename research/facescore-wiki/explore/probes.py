"""The 14 fixed zero-shot prompt pairs (EXPLORE.md, analysis C). (name, group, positive, negative)"""
PROBES = [
    ("sick", "biological", "a photo of a sick person", "a photo of a healthy person"),
    ("looks_older", "biological", "a photo of a person who looks older than their age", "a photo of a person who looks younger than their age"),
    ("tired", "biological", "a photo of a tired, exhausted person", "a photo of a well-rested, energetic person"),
    ("smoker", "biological", "a photo of a heavy smoker", "a photo of a non-smoker"),
    ("overweight", "biological", "a photo of an overweight person", "a photo of a slim person"),
    ("wrinkled", "biological", "a photo of a person with a wrinkled face", "a photo of a person with smooth skin"),
    ("grey_hair", "biological", "a photo of a person with grey hair", "a photo of a person with dark hair"),
    ("pale", "biological", "a photo of a person with pale, sallow skin", "a photo of a person with a healthy complexion"),
    ("black_white", "context", "a black and white photo of a person", "a color photo of a person"),
    ("studio", "context", "a professional studio portrait", "a casual snapshot of a person"),
    ("athlete", "context", "a photo of an athlete", "a photo of an office worker"),
    ("soldier", "context", "a photo of a soldier in uniform", "a photo of a civilian"),
    ("politician", "context", "a photo of a politician in a suit", "a photo of an artist"),
    ("smiling", "context", "a photo of a smiling person", "a photo of a serious person"),
]
