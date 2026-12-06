# Case, Polity, Year, Group, Regime (for within-dynasty analysis), Phase
S = [
 # ORIGINS
 ('O01','Erlitou culture polity (Yi-Luo basin)',-1700,'origin','Erlitou','single'),
 ('O02','Shang state (Erligang phase)',-1500,'origin','Shang','early'),
 ('O03','Shang state (Anyang phase)',-1200,'origin','Shang','late'),
 ('O04','Western Zhou royal state',-1000,'origin','Western Zhou','early'),
 ('O05','Western Zhou royal state',-850,'origin','Western Zhou','late'),
 ('O06','State of Qi (Spring and Autumn period)',-650,'origin','Qi','single'),
 ('O07','State of Qin (Warring States, after Shang Yang reforms)',-330,'origin','Qin state','early'),
 ('O08','State of Qin (Warring States)',-250,'origin','Qin state','late'),
 # UNIFIED
 ('U01','Qin empire',-215,'unified','Qin','single'),
 ('U02','Western Han',-180,'unified','Western Han','early'),
 ('U03','Western Han',-100,'unified','Western Han','mid'),
 ('U04','Western Han',-20,'unified','Western Han','late'),
 ('U05','Xin (Wang Mang)',15,'unified','Xin','single'),
 ('U06','Eastern Han',50,'unified','Eastern Han','early'),
 ('U07','Eastern Han',120,'unified','Eastern Han','mid'),
 ('U08','Eastern Han',185,'unified','Eastern Han','late'),
 ('U09','Western Jin',285,'unified','Western Jin','early'),
 ('U10','Western Jin',305,'unified','Western Jin','late'),
 ('U11','Eastern Jin',330,'unified','Eastern Jin','early'),
 ('U12','Eastern Jin',390,'unified','Eastern Jin','late'),
 ('U13','Sui',590,'unified','Sui','early'),
 ('U14','Sui',612,'unified','Sui','late'),
 ('U15','Tang',630,'unified','Tang','early'),
 ('U16','Tang',720,'unified','Tang','mid'),
 ('U17','Tang',790,'unified','Tang','mid2'),
 ('U18','Tang',880,'unified','Tang','late'),
 ('U19','Northern Song',980,'unified','Northern Song','early'),
 ('U20','Northern Song',1050,'unified','Northern Song','mid'),
 ('U21','Northern Song',1110,'unified','Northern Song','late'),
 ('U22','Southern Song',1140,'unified','Southern Song','early'),
 ('U23','Southern Song',1200,'unified','Southern Song','mid'),
 ('U24','Southern Song',1260,'unified','Southern Song','late'),
 ('U25','Yuan',1290,'unified','Yuan','early'),
 ('U26','Yuan',1330,'unified','Yuan','mid'),
 ('U27','Yuan',1360,'unified','Yuan','late'),
 ('U28','Ming',1400,'unified','Ming','early'),
 ('U29','Ming',1500,'unified','Ming','mid'),
 ('U30','Ming',1580,'unified','Ming','mid2'),
 ('U31','Ming',1635,'unified','Ming','late'),
 ('U32','Qing',1690,'unified','Qing','early'),
 ('U33','Qing',1760,'unified','Qing','mid'),
 ('U34','Qing',1830,'unified','Qing','mid2'),
 ('U35','Qing',1890,'unified','Qing','late'),
 ('U36','Republic of China (Beiyang)',1915,'unified','Republic of China','early'),
 ('U37','Republic of China (Nationalist government)',1935,'unified','Republic of China','mid'),
 ('U38','Republic of China (Nationalist government)',1946,'unified','Republic of China','late'),
 ('U39',"People's Republic of China",1955,'unified',"People's Republic",'early'),
 ('U40',"People's Republic of China",1975,'unified',"People's Republic",'mid'),
 ('U41',"People's Republic of China",1995,'unified',"People's Republic",'mid2'),
 ('U42',"People's Republic of China",2020,'unified',"People's Republic",'late'),
 # DIVISION
 ('D01','Cao Wei (Three Kingdoms)',240,'division','Cao Wei','single'),
 ('D02','Eastern Wu (Three Kingdoms)',240,'division','Eastern Wu','single'),
 ('D03','Shu Han (Three Kingdoms)',240,'division','Shu Han','single'),
 ('D04','Former Qin (Sixteen Kingdoms)',375,'division','Former Qin','single'),
 ('D05','Northern Wei',450,'division','Northern Wei','early'),
 ('D06','Northern Wei',500,'division','Northern Wei','late'),
 ('D07','Liu Song (Southern dynasties)',440,'division','Liu Song','single'),
 ('D08','Liang (Southern dynasties)',530,'division','Liang','single'),
 ('D09','Later Tang (Five Dynasties)',930,'division','Later Tang','single'),
 ('D10','Southern Tang (Ten Kingdoms)',950,'division','Southern Tang','single'),
 ('D11','Later Zhou (Five Dynasties)',955,'division','Later Zhou','single'),
 ('D12','Liao (Khitan)',1050,'division','Liao','single'),
 ('D13','Western Xia (Tangut)',1100,'division','Western Xia','single'),
 ('D14','Jin (Jurchen)',1150,'division','Jin','early'),
 ('D15','Jin (Jurchen)',1200,'division','Jin','late'),
]
def band(y):
    if y<-1050: return 'early state, bronze age'
    if y<-221: return 'archaic/classical states, bronze-to-iron age'
    if y<600: return 'classical agrarian'
    if y<1500: return 'medieval agrarian'
    if y<1800: return 'early modern agrarian'
    if y<1950: return 'industrialising (19th–20th c.)'
    if y<1985: return 'industrialising (mid-20th c.)'
    return 'late industrial (1990s–2020s)'
PEERS={
 'early state, bronze age':'Old Babylonian and Middle Kingdom Egypt, Hittites, Mycenae, Indus (late), early Mesoamerican Olmec',
 'archaic/classical states, bronze-to-iron age':'Neo-Assyria, Achaemenid Persia, Greek poleis, Magadha/Maurya, Carthage, Roman Republic',
 'classical agrarian':'Rome, Parthia/Sasanians, Kushan, Gupta, Byzantium (early)',
 'medieval agrarian':'Abbasids, Byzantium, Carolingians, Fatimids, Chola, Delhi Sultanate, Holy Roman Empire, Mamluks',
 'early modern agrarian':'Ottomans, Mughals, Safavids, Habsburgs, Russia, Tokugawa Japan, France',
 'industrialising (19th–20th c.)':'Britain, France, Germany, Russia, Ottomans, Japan, Austria-Hungary, USA, India (colonial)',
 'industrialising (mid-20th c.)':'USSR, India, Japan, USA, Indonesia, Brazil, Western Europe',
 'late industrial (1990s–2020s)':'USA, EU states, Japan, India, Russia, Brazil, South Korea',
}
BATCH={'A':lambda y:y<400,'B':lambda y:400<=y<1300,'C':lambda y:y>=1300}
