"""Skewed, UK-like name frequencies for synthetic people.

Surnames: about 420 real surnames, roughly in descending UK frequency, then a long
tail of plausible English place-name surnames built from roots and suffixes
(Ashworth, Bramley, ...). Weights follow a Zipf-like curve, so a few names
(SMITH, JONES) are very common and most are rare. SMITH gets about 1.2% of
people, close to its real share.

Forenames: ordered roughly by frequency among adult UK company officers, with
Zipf-like weights. DAVID and SARAH are common; most names are not.
"""

from __future__ import annotations

import random

HEAD_SURNAMES = """
Smith Jones Williams Taylor Brown Davies Evans Wilson Thomas Johnson Roberts Robinson Thompson
Wright Walker White Edwards Hughes Green Hall Lewis Harris Clarke Patel Jackson Wood Turner
Martin Cooper Hill Ward Morris Moore Clark Lee King Baker Harrison Morgan Allen James Scott
Phillips Watson Davis Parker Price Bennett Young Griffiths Mitchell Kelly Cook Carter Richardson
Bailey Collins Bell Shaw Murphy Miller Cox Richards Khan Marshall Anderson Simpson Ellis Adams
Singh Begum Wilkinson Foster Chapman Powell Webb Rogers Gray Mason Ali Hunt Hussain Campbell
Matthews Owen Palmer Holmes Mills Barnes Knight Lloyd Butler Russell Barker Fisher Stevens
Jenkins Murray Dixon Harvey Graham Pearson Ahmed Fletcher Walsh Kaur Gibson Howard Andrews
Stewart Elliott Reynolds Saunders Payne Fox Ford Pearce Day Brooks West Lawrence Cole Atkinson
Bradley Spencer Gill Dawson Ball Burton O'Brien Watts Rose Booth Perry Ryan Grant Wells
Armstrong Francis Rees Hayes Hart Hudson Newman Barrett Webster Hunter Gregory Carr Lowe Page
Marsh Riley Dunn Woods Parsons Berry Stone Reid Holland Hawkins Harding Porter Robertson Newton
Oliver Reed Kennedy Williamson Bird Gardner Shah Dean Lane Cooke Bates Henderson Parry Burgess
Bishop Walton Burns Nicholson Shepherd Ross Cross Long Freeman Warren Nicholls Hamilton Byrne
Sutton McDonald Yates Hodgson Robson Curtis Hopkins O'Connor Harper Coleman Watkins Moss
McCarthy Chambers O'Neill Griffin Sharp Hardy Wheeler Potter Osborne Johnston Gordon Doyle
Wallace George Jordan Hutchinson Rowe Burke May Pritchard Gilbert Willis Higgins Read Miles
Stevenson Stephenson Hammond Arnold Buckley Walters Hewitt Barber Nelson Slater Austin Sullivan
Whitehead Mann Frost Lambert Stephens Blake Akhtar Lynch Goodwin Barton Woodward Thomson
Cunningham Quinn Barnett Baxter Bibi Clayton Nash Greenwood Jennings Holt Kemp Poole Gallagher
Bond Stokes Tucker Davidson Fowler Heath Norman Middleton Lawson Banks French Stanley Jarvis
Gibbs Ferguson Hayward Carroll Douglas Dickinson Todd Barlow Peters Lucas Knowles Hartley Miah
Simmons Morton Alexander Field Morrison Norris Townsend Preston Hancock Thornton Baldwin Burrows
Briggs Storey Pugh Sharma Gupta Chen Wang Zhang Li Liu Nguyen Tran Kowalski Nowak Wisniewski
Wojcik Kaminski Popescu Ionescu Popa Rossi Russo Romano Ferrari Esposito Garcia Fernandez
Rodriguez Martinez Lopez Silva Santos Pereira Ferreira Costa Okafor Adeyemi Okonkwo Mensah Osei
Boateng Asante Yilmaz Ozturk Kaya Demir Ivanov Petrov Kovalenko Shevchenko Dimitrov Georgiev
Kazlauskas Mohamed Hassan Ibrahim Abdullah Rahman Islam Uddin Chowdhury Hossain Iqbal Malik
Mahmood Akram Butt Mirza Qureshi Siddiqui Choudhury Desai Mehta Joshi Rao Reddy Nair Pillai
Kumar Thakur Bose Das Banerjee MacLeod MacDonald Mackenzie Fraser Cameron Sinclair Munro
Fitzgerald
""".split() + ["Van Der Berg", "De Souza", "Al-Hassan", "Smith-Jones"]

_ROOTS = """Ash Brad Black Brook Bram Brom Bur Cal Car Chad Chell Cliff Crom Dar Den Dun Elm Ever
Fair Farn Gar Glad Gold Hal Ham Hart Hay Hazel Hol Horn Kel Ken Kirk Lang Lin Lock Mal Mar Mid
Mor Nor Oak Pen Pres Rad Rams Red Rock Sal Shel Stan Stock Sum Thorn Tal Wal Wes Whit Win Wor
Yar Bex Cran""".split()
_SUFFIXES = "worth ley ton ford field by wood ham well bury shaw combe stead wick den more".split()


def _build_surnames() -> list[str]:
    seen = {s.lower() for s in HEAD_SURNAMES}
    tail = []
    for root in _ROOTS:
        for suffix in _SUFFIXES:
            name = root + suffix
            if name.lower() not in seen:
                seen.add(name.lower())
                tail.append(name)
    random.Random(0).shuffle(tail)  # fixed order, independent of the generation seed
    return HEAD_SURNAMES + tail


SURNAMES = _build_surnames()
SURNAME_WEIGHTS = [1 / (rank + 20) for rank in range(len(SURNAMES))]

MALE_FORENAMES = """
David John Michael Paul Andrew Mark James Richard Peter Stephen Robert Christopher Daniel
Thomas Matthew Simon Ian Steven Gary Martin Jonathan Anthony Neil Adam Philip Kevin Mohammed
Benjamin Alexander Lee Jason Graham Nicholas Craig Darren Stuart Samuel Wayne Colin Alan Keith
Timothy Ryan William Joseph Carl Russell Shaun Dean Scott Sean Liam Jack George Oliver Harry
Luke Callum Lewis Jamie Jordan Joshua Nathan Aaron Edward Charles Henry Ali Omar Hassan Ahmed
Imran Arjun Rahul Vikram Ravi Sanjay Amit Wei Jun Hao Piotr Tomasz Marek Krzysztof Andrei Ionut
Mihai Luca Marco Giuseppe Carlos Diego Jose Kwame Chinedu Tunde Emeka Kieran Gareth Rhys Owain
Dylan Connor Declan Patrick Hugh Rupert Giles Jean-Paul Ruben Mateusz Nikolai Yusuf Bilal Zain
""".split()

FEMALE_FORENAMES = """
Sarah Emma Claire Nicola Laura Rachel Helen Lisa Louise Victoria Joanne Rebecca Michelle
Catherine Elizabeth Karen Amanda Jennifer Kelly Charlotte Hannah Jessica Sophie Amy Lucy Katie
Samantha Natalie Gemma Kirsty Lauren Stephanie Emily Jane Susan Alison Caroline Anna Julie
Deborah Fiona Melanie Hayley Kerry Zoe Jade Chloe Megan Ellie Holly Grace Olivia Isabel Alice
Fatima Aisha Zara Ayesha Priya Anjali Neha Pooja Mei Li Xin Agnieszka Katarzyna Magdalena
Joanna Elena Maria Ioana Andreea Giulia Sofia Francesca Ana Ngozi Amara Adaeze Abena Siobhan
Niamh Aoife Bethan Catrin Rhiannon Mary-Jane Imogen Harriet Georgina Aleksandra Yasmin Nadia
Leila Shabana Rukhsana Tanya Natasha
""".split()


def _zipf(n: int, k: float) -> list[float]:
    return [1 / (rank + k) for rank in range(n)]


MALE_WEIGHTS = _zipf(len(MALE_FORENAMES), 10)
FEMALE_WEIGHTS = _zipf(len(FEMALE_FORENAMES), 10)
