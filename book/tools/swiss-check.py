# swiss-check.py 'YYYY-MM-DD HH:MM': Swiss Ephemeris (Moshier, Lahiri, Bangkok) for the same moment as run-app.mjs
import sys, swisseph as swe
y, mo, d = map(int, sys.argv[1][:10].split('-')); h, mi = map(int, sys.argv[1][11:].split(':'))
jd = swe.julday(y, mo, d, h - 7 + mi / 60)           # Thai time is UT+7
swe.set_sid_mode(swe.SIDM_LAHIRI)
F = swe.FLG_MOSEPH | swe.FLG_SIDEREAL
B = [('๑', swe.SUN), ('๒', swe.MOON), ('๓', swe.MARS), ('๔', swe.MERCURY), ('๕', swe.JUPITER),
     ('๖', swe.VENUS), ('๗', swe.SATURN), ('๐', swe.URANUS), ('๘', swe.MEAN_NODE)]
for g, b in B:
    print(f'{g} {swe.calc_ut(jd, b, F)[0][0]:8.3f}°')
cusps, ascmc = swe.houses_ex(jd, 13.75, 100.50, b'W', F)
print(f'ล {ascmc[0]:8.3f}°')
