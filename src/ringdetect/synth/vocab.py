"""Word lists for the synthetic generator.

All addresses, postcodes and names are fictional combinations. No real
formation-agent address is used.
"""

MALE_FORENAMES = [
    "James", "John", "David", "Michael", "Daniel", "Thomas", "Matthew", "Andrew", "Mark", "Paul",
    "Christopher", "Richard", "Robert", "Peter", "Simon", "Stephen", "Adam", "Ben", "Samuel",
    "Joseph", "Ryan", "Lewis", "Callum", "Jack", "Harry", "Oliver", "George", "William", "Alex",
    "Mohammed", "Ali", "Omar", "Hassan", "Arjun", "Rahul", "Vikram", "Ravi", "Sanjay", "Wei",
    "Jun", "Piotr", "Tomasz", "Marek", "Andrei", "Ionut", "Luca", "Marco", "Carlos", "Diego",
    "Kwame", "Chinedu", "Tunde", "Emeka", "Sean", "Liam", "Connor", "Kieran", "Gareth", "Rhys",
    "Jean-Paul",
]
FEMALE_FORENAMES = [
    "Sarah", "Emma", "Laura", "Rachel", "Hannah", "Sophie", "Charlotte", "Emily", "Jessica",
    "Rebecca", "Amy", "Lucy", "Katie", "Claire", "Helen", "Nicola", "Louise", "Victoria", "Anna",
    "Fatima", "Aisha", "Zara", "Priya", "Anjali", "Neha", "Mei", "Li", "Agnieszka", "Katarzyna",
    "Elena", "Maria", "Ioana", "Giulia", "Sofia", "Ngozi", "Amara", "Chloe", "Megan", "Ellie",
    "Mary-Jane", "Siobhan", "Niamh", "Aoife", "Bethan", "Catrin", "Grace", "Holly",
]
FORENAMES = MALE_FORENAMES + FEMALE_FORENAMES

SURNAMES = [
    "Smith", "Jones", "Williams", "Taylor", "Brown", "Davies", "Evans", "Wilson", "Thomas",
    "Johnson", "Roberts", "Robinson", "Thompson", "Wright", "Walker", "White", "Edwards", "Hughes",
    "Green", "Hall", "Lewis", "Harris", "Clarke", "Patel", "Jackson", "Wood", "Turner", "Martin",
    "Cooper", "Hill", "Ward", "Morris", "Moore", "Clark", "Lee", "King", "Baker", "Harrison",
    "Morgan", "Allen", "James", "Scott", "Phillips", "Watson", "Davis", "Parker", "Price",
    "Bennett", "Young", "Griffiths", "Mitchell", "Kelly", "Cook", "Carter", "Richardson", "Bailey",
    "Collins", "Bell", "Shaw", "Murphy", "Miller", "Cox", "Richards", "Khan", "Marshall",
    "Anderson", "Simpson", "Ellis", "Adams", "Singh", "Begum", "Wilkinson", "Foster", "Chapman",
    "Powell", "Webb", "Rogers", "Gray", "Mason", "Ali", "Hunt", "Hussain", "Campbell", "Matthews",
    "Owen", "Palmer", "Holmes", "Mills", "Barnes", "Knight", "Lloyd", "Butler", "Russell",
    "Barker", "Fisher", "Stevens", "Jenkins", "Murray", "Dixon", "Harvey", "Ahmed", "Shah",
    "Sharma", "Gupta", "Kaur", "Chen", "Wang", "Zhang", "Nguyen", "Kowalski", "Nowak",
    "Wisniewski", "Popescu", "Ionescu", "Rossi", "Romano", "Garcia", "Fernandez", "Silva",
    "Okafor", "Adeyemi", "Mensah", "Osei", "O'Brien", "O'Connor", "McDonald", "MacLeod",
    "Fitzgerald", "Van Der Berg", "De Souza", "Al-Hassan", "Smith-Jones", "Ozturk", "Yilmaz",
]

NATIONALITIES = [  # (value, weight)
    ("British", 72), ("Indian", 4), ("Polish", 3), ("Romanian", 3), ("Pakistani", 2),
    ("Chinese", 2), ("Italian", 2), ("Nigerian", 2), ("Irish", 1.5), ("Portuguese", 1.5),
    ("Spanish", 1), ("Turkish", 1), ("Bulgarian", 1), ("American", 1), ("German", 1),
    ("French", 1), ("Lithuanian", 0.5), ("Ukrainian", 0.5),
]

COUNTRIES_OF_RESIDENCE = [
    ("England", 70), ("United Kingdom", 16), ("Scotland", 5), ("Wales", 3),
    ("Northern Ireland", 1.5), ("Ireland", 1), ("United States", 1), ("Spain", 1),
    ("United Arab Emirates", 0.8), ("Poland", 0.7),
]

TOWNS = [  # (locality, postcode area)
    ("London", "E"), ("London", "N"), ("London", "SE"), ("London", "SW"), ("London", "W"),
    ("London", "NW"), ("London", "EC"), ("Manchester", "M"), ("Birmingham", "B"), ("Leeds", "LS"),
    ("Liverpool", "L"), ("Bristol", "BS"), ("Sheffield", "S"), ("Nottingham", "NG"),
    ("Leicester", "LE"), ("Coventry", "CV"), ("Bradford", "BD"), ("Cardiff", "CF"),
    ("Glasgow", "G"), ("Edinburgh", "EH"), ("Newcastle upon Tyne", "NE"), ("Reading", "RG"),
    ("Milton Keynes", "MK"), ("Luton", "LU"), ("Brighton", "BN"), ("Southampton", "SO"),
    ("Cambridge", "CB"), ("Oxford", "OX"), ("Norwich", "NR"), ("Exeter", "EX"),
    ("Ilford", "IG"), ("Croydon", "CR"), ("Harrow", "HA"), ("Slough", "SL"), ("Wolverhampton", "WV"),
]

STREET_NAMES = [
    "Oak", "Elm", "Station", "Victoria", "Church", "Park", "Mill", "Kings", "Queens", "High",
    "Market", "Bridge", "Castle", "North", "South", "Grange", "Manor", "Meadow", "Albert",
    "Cedar", "Willow", "Hawthorn", "Greenhill", "Brook", "Chapel", "Springfield", "Highfield",
    "Ashford", "Belmont", "Carlton", "Clifton", "Dalton", "Fairview", "Gladstone", "Harcourt",
    "Kingsley", "Lancaster", "Marlborough", "Newton", "Orchard", "Prospect", "Richmond",
    "Salisbury", "Trinity", "Wellington", "Windsor", "York", "Hampton", "Stanley", "Beech",
]

STREET_TYPES = [("Street", 30), ("Road", 35), ("Lane", 10), ("Avenue", 10), ("Close", 5),
                ("Way", 4), ("Drive", 4), ("Place", 2)]
STREET_ABBREV = {"Street": "St", "Road": "Rd", "Lane": "Ln", "Avenue": "Ave", "Close": "Cl",
                 "Way": "Way", "Drive": "Dr", "Place": "Pl"}

BUILDINGS = ["House", "Court", "Chambers", "Business Centre", "Point", "Works", "Exchange"]

ADJECTIVES = [
    "BRIGHT", "BLUE", "GREEN", "RED", "SILVER", "GOLDEN", "SWIFT", "NOBLE", "PRIME", "TRUE",
    "BOLD", "CLEAR", "FIRST", "NEW", "NORTHERN", "SOUTHERN", "EASTERN", "WESTERN", "ROYAL",
    "SMART", "ELITE", "PREMIER", "URBAN", "COASTAL", "ALPINE", "HAPPY", "LUCKY", "QUICK", "SOLID",
]
NOUNS = [
    "OAK", "PINE", "CEDAR", "MAPLE", "FOX", "HAWK", "EAGLE", "LION", "WOLF", "BEAR", "STONE",
    "BRIDGE", "TOWER", "HARBOUR", "FIELD", "MEADOW", "RIVERSIDE", "SUMMIT", "ANCHOR", "BEACON",
    "COMPASS", "LANTERN", "ARROW", "CROWN", "KEY", "LEAF", "WAVE", "PEAK", "VALLEY", "ORCHARD",
    "SPARROW", "ROBIN", "WILLOW", "IVY", "ACORN", "FALCON", "PHOENIX", "HORIZON", "NOVA", "ATLAS",
]

# Industry word -> plausible SIC codes. Benign companies mostly get specific codes.
INDUSTRIES = {
    "CONSULTING": ["70229", "62020"], "PLUMBING": ["43220"], "ELECTRICAL": ["43210"],
    "BUILDERS": ["41202", "43999"], "ROOFING": ["43910"], "CLEANING": ["81210", "81222"],
    "LOGISTICS": ["49410", "52290"], "TRANSPORT": ["49410"], "CATERING": ["56210"],
    "DESIGN": ["74100"], "MEDIA": ["73110", "59111"], "DIGITAL": ["62012", "73110"],
    "TECH": ["62020", "62012"], "SOFTWARE": ["62012"], "PROPERTIES": ["68209", "68100"],
    "LETTINGS": ["68209"], "CARE": ["88100", "87300"], "BEAUTY": ["96020"], "FITNESS": ["93130"],
    "MOTORS": ["45112", "45200"], "ACCOUNTANCY": ["69201"], "RECRUITMENT": ["78109"],
    "MARKETING": ["73110"], "FOODS": ["10890", "47110"], "KITCHENS": ["43320"],
    "LANDSCAPING": ["81300"], "SECURITY": ["80100"], "TRAINING": ["85590"], "PHOTOGRAPHY": ["74201"],
    "DENTAL": ["86230"], "PHARMACY": ["47730"], "TAXIS": ["49320"], "BARBERS": ["96020"],
    "ENGINEERING": ["71129"], "ARCHITECTS": ["71111"], "EVENTS": ["82302"], "TRAVEL": ["79110"],
}
# Generic suffix words. Many legitimate names use these, which is what makes
# template matching noisy.
GENERIC_WORDS = ["HOLDINGS", "GROUP", "VENTURES", "TRADING", "SOLUTIONS", "SERVICES",
                 "ENTERPRISES", "CAPITAL", "INVESTMENTS", "GLOBAL", "INTERNATIONAL", "PARTNERS"]
LEGAL_SUFFIXES = [("LTD", 75), ("LIMITED", 25)]

# Generic SIC codes, weighted. Shell rings favour these.
GENERIC_SIC = [("82990", 3), ("96090", 3), ("70229", 3), ("64209", 2), ("99999", 1),
               ("47910", 2), ("46900", 2), ("74909", 2)]

# Theme words that are NOT in configs/themes.yaml. Rings draw part of their names
# from here so the evaluation does not only reward recalling the exact lexicon.
HELDOUT_THEME_WORDS = {
    "landmarks": ["COLOSSUS", "ZIGGURAT", "BIG BEN", "OBELISK", "CITADEL", "MAJESTIC ARCH",
                  "GIZA", "MACHU", "PICCHU", "UFFIZI", "BRANDENBURG", "TOWER BRIDGE"],
    "rivers": ["ORINOCO", "LIMPOPO", "INDUS", "DNIEPER", "LOIRE", "TAGUS", "ELBE", "ODER"],
    "cities": ["KRAKOW", "BRUGES", "SEVILLE", "VERONA", "BERGEN", "PORTO", "NAPLES"],
    "gems": ["QUARTZ", "BERYL", "JASPER", "SPINEL", "TOURMALINE", "PERIDOT"],
    "planets": ["ANDROMEDA", "POLARIS", "RIGEL", "CASSIOPEIA", "ALTAIR", "LYRA"],
}

FOREIGN_REGISTRIES = ["Seychelles", "British Virgin Islands", "Cyprus", "Belize", "Marshall Islands",
                      "United Arab Emirates", "Delaware, United States"]
