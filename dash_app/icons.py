"""
Small outline icons, drawn here so the console needs no icon package or web font.

Each one becomes a CSS mask, which means it takes the colour of its context.
Use className="ic i-<name>".
"""
from urllib.parse import quote

ROUND = "<circle cx='12' cy='12' r='9'/>"
SHAPES = {
    "grid": "<path d='M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z'/>",
    "scale": "<path d='M12 4v16M7 20h10M5 7h14M5 7l-3 7h6zM19 7l-3 7h6z'/>",
    "list": "<path d='M9 6h12M9 12h12M9 18h12M4 6h.01M4 12h.01M4 18h.01'/>",
    "sliders": "<path d='M3 7h9M18 7h3M3 17h3M12 17h9'/><circle cx='15' cy='7' r='3'/><circle cx='9' cy='17' r='3'/>",
    "chip": "<path d='M6 6h12v12H6zM10 10h4v4h-4zM9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4'/>",
    "card": "<rect x='2' y='5' width='20' height='14' rx='2'/><path d='M2 10h20M6 15h4'/>",
    "alert": "<path d='M12 3.5 22 20.5H2zM12 10v4.5M12 17.5v.01'/>",
    "money": "<rect x='2' y='6' width='20' height='12' rx='2'/><circle cx='12' cy='12' r='3'/><path d='M6 12h.01M18 12h.01'/>",
    "bars": "<path d='M4 20v-7M10 20V4M16 20V10M21 20H3'/>",
    "target": ROUND + "<circle cx='12' cy='12' r='5'/><circle cx='12' cy='12' r='1'/>",
    "clock": ROUND + "<path d='M12 7v5l3.5 2'/>",
    "shield": "<path d='M12 3l8 3v6c0 5-3.5 8-8 9.5C7.500 20 4 17 4 12V6zM8.500 12l2.500 2.500 4.500-5'/>",
    "trend": "<path d='M3 17l6-6 4 4 8-8M15 7h6v6'/>",
    "people": "<circle cx='9' cy='8' r='3.500'/><path d='M2.500 20c0-4 3-6 6.500-6s6.500 2 6.500 6M16 4.800a3.500 3.500 0 0 1 0 6.400M18.500 14.500c2 .9 3 2.800 3 5.500'/>",
    "missed": ROUND + "<path d='M9 9l6 6M15 9l-6 6'/>",
    "caught": ROUND + "<path d='M8 12.500l2.800 2.800L16 9.500'/>",
    "search": "<circle cx='11' cy='11' r='7'/><path d='M21 21l-5-5'/>",
    "moon": "<path d='M20 14.500A8.500 8.500 0 0 1 9.500 4a8.500 8.500 0 1 0 10.500 10.500z'/>",
    "play": "<path d='M7 4l13 8-13 8z'/>",
    "pause": "<path d='M8 5v14M16 5v14'/>",
}


def css():
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='#000' "
           "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{}</svg>")
    return "".join(f'.i-{name}{{--i:url("data:image/svg+xml,{quote(svg.format(body))}")}}'
                   for name, body in SHAPES.items())
