"""Display colors only. Class identities and model semantics are unchanged."""
CLASS_RGB = {
    'motorcycle': (50, 130, 255),
    'pillion_helmet': (50, 220, 90),
    'pillion_no_helmet': (255, 165, 0),
    'rider_helmet': (200, 90, 245),
    'rider_no_helmet': (245, 60, 60),
}
RECOVERY_RGB = (180, 180, 180)

def class_bgr(label):
    return tuple(reversed(CLASS_RGB.get(label, RECOVERY_RGB)))

def legend_html():
    chips = ''.join(f'<span style="color:rgb{rgb};background:#122033;padding:5px 9px;border-radius:4px">{name}</span>' for name,rgb in CLASS_RGB.items())
    return '<div style="display:flex;flex-wrap:wrap;gap:6px;margin:8px 0">'+chips+'</div>'
