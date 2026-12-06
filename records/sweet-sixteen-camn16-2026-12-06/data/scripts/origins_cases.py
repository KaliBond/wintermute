S=[
('CH1','China','Liangzhu culture polity (lower Yangtze)',-3000),
('CH2','China','Taosi polity (Shanxi)',-2200),
('CH3','China','Shimao polity (northern Shaanxi)',-2100),
('CH4','China','Erlitou culture polity (Yi-Luo basin)',-1700),
('CH5','China','Shang state (Erligang phase)',-1500),
('CH6','China','Shang state (Anyang phase)',-1200),
('CH7','China','Western Zhou royal state',-1000),
('ME1','Mesopotamia','Uruk (Late Uruk period city-state)',-3300),
('ME2','Mesopotamia','Early Dynastic Sumerian city-states (Ur and Lagash)',-2600),
('ME3','Mesopotamia','Akkadian empire',-2250),
('ME4','Mesopotamia','Third Dynasty of Ur (Ur III state)',-2050),
('ME5','Mesopotamia','Old Babylonian state under Hammurabi',-1750),
('EG1','Egypt','Upper Egyptian polity (Naqada III / Dynasty 0)',-3150),
('EG2','Egypt','Early Dynastic Egypt (1st–2nd Dynasty)',-2900),
('EG3','Egypt','Old Kingdom Egypt (4th Dynasty)',-2550),
('EG4','Egypt','Egypt in the First Intermediate Period (Herakleopolis and Thebes)',-2150),
('EG5','Egypt','Middle Kingdom Egypt (12th Dynasty)',-1900),
('EG6','Egypt','New Kingdom Egypt (18th Dynasty)',-1400),
('IN1','Indus','Early Harappan regional polities (Kot Diji phase)',-2800),
('IN2','Indus','Mature Harappan civilisation (early mature phase)',-2500),
('IN3','Indus','Mature Harappan civilisation (late mature phase)',-2100),
('IN4','Indus','Late Harappan (Cemetery H and regional phases)',-1800),
]
def band(y):
    if y<-3000: return '4th millennium BCE (late Chalcolithic and first cities)'
    if y<-2400: return 'early 3rd millennium BCE'
    if y<-2000: return 'late 3rd millennium BCE'
    if y<-1500: return 'early 2nd millennium BCE'
    return 'late 2nd millennium BCE'
PEERS={
 '4th millennium BCE (late Chalcolithic and first cities)':'Uruk-period Mesopotamia, Naqada Egypt, Susa (Elam), Arslantepe (Anatolia), Yangshao/early Liangzhu China, Tripolye mega-sites',
 'early 3rd millennium BCE':'Early Dynastic Sumer, Early Dynastic and Old Kingdom Egypt, Early and Mature Harappan, Ebla, Elam, Liangzhu, Caral/Norte Chico, Early Minoan',
 'late 3rd millennium BCE':'Akkad, Ur III, late Old Kingdom and First Intermediate Egypt, Mature Harappan, Ebla, Elam, Taosi, Shimao, Longshan centres',
 'early 2nd millennium BCE':'Old Babylonian and Old Assyrian states, Middle Kingdom Egypt, Late Harappan, Erlitou, Minoan palaces, Hittite Old Kingdom, Mari',
 'late 2nd millennium BCE':'New Kingdom Egypt, Kassite Babylonia, Middle Assyria, Hittite empire, Mycenae, Shang China, Mitanni, Olmec',
}
