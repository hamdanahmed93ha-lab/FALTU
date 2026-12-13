import sqlite3
import numpy as np

DB_NAME = "akatsuki.db"

DEPARTMENTS = [
    ("BCA", "Bachelor of Computer Applications", "HOD_BCA", "Dr. Rajeshwari Rao", "hod.bca@faltu.edu.in"),
    ("BBA", "Bachelor of Business Administration", "HOD_BBA", "Prof. Vikramaditya Nair", "hod.bba@faltu.edu.in"),
    ("BCOM", "Bachelor of Commerce", "HOD_BCOM", "Dr. Meenakshi Iyer", "hod.bcom@faltu.edu.in"),
    ("BSC", "Bachelor of Science", "HOD_BSC", "Dr. Suresh Kulkarni", "hod.bsc@faltu.edu.in"),
    ("BTECH", "Bachelor of Technology", "HOD_BTECH", "Dr. Anirudh Deshmukh", "hod.btech@faltu.edu.in"),
]

# Exact student counts per (Department, Year): (1st Year, 2nd Year, 3rd Year) = 702 Total
EXACT_INTAKE = {
    "BCA":   {1: 57, 2: 52, 3: 43},
    "BBA":   {1: 41, 2: 38, 3: 38},
    "BCOM":  {1: 49, 2: 51, 3: 49},
    "BSC":   {1: 32, 2: 32, 3: 32},
    "BTECH": {1: 72, 2: 65, 3: 51},
}

DEPT_BASELINES = {
    "BCA":   {"base_att": 78.5, "base_int": 18.8, "base_cgpa": 7.4},
    "BBA":   {"base_att": 74.0, "base_int": 17.5, "base_cgpa": 7.1},
    "BCOM":  {"base_att": 76.0, "base_int": 17.2, "base_cgpa": 7.0},
    "BSC":   {"base_att": 82.0, "base_int": 18.0, "base_cgpa": 7.3},
    "BTECH": {"base_att": 80.5, "base_int": 18.4, "base_cgpa": 7.5},
}

TEACHERS = [
    ("TCH_BCA_01", "Prof. Kavitha Shetty", "BCA", "BCA301", "Data Structures & Algorithms"),
    ("TCH_BCA_02", "Prof. Arjun Menon", "BCA", "BCA302", "Python & Artificial Intelligence"),
    ("TCH_BCA_03", "Prof. Naveen Bhat", "BCA", "BCA303", "Database Management Systems"),
    ("TCH_BBA_01", "Prof. Sneha Joshi", "BBA", "BBA301", "Marketing Management"),
    ("TCH_BBA_02", "Prof. Karan Verma", "BBA", "BBA302", "Financial Accounting"),
    ("TCH_BBA_03", "Prof. Pooja Hegde", "BBA", "BBA303", "HR & Organizational Behavior"),
    ("TCH_BCOM_01", "Prof. Deepak Sinha", "BCOM", "BCM301", "Corporate Taxation"),
    ("TCH_BCOM_02", "Prof. Lakshmi Murthy", "BCOM", "BCM302", "Auditing & Assurance"),
    ("TCH_BCOM_03", "Prof. Rohan Pillai", "BCOM", "BCM303", "Business & Corporate Law"),
    ("TCH_BSC_01", "Dr. Nandini Gowda", "BSC", "BSC301", "Quantum Mechanics"),
    ("TCH_BSC_02", "Prof. Harsha Das", "BSC", "BSC302", "Applied Statistics"),
    ("TCH_BSC_03", "Prof. Swathi Krishnan", "BSC", "BSC303", "Linear Algebra"),
    ("TCH_BTECH_01", "Dr. Siddharth Gupta", "BTECH", "BTH301", "Machine Learning Systems"),
    ("TCH_BTECH_02", "Prof. Divya Choudhury", "BTECH", "BTH302", "Cloud & Distributed Systems"),
    ("TCH_BTECH_03", "Prof. Tarun Mishra", "BTECH", "BTH303", "Operating Systems & Networks"),
]

# 720+ Distinct Celebrities, Creators, Athletes, Musicians & Tech Icons
UNIQUE_CELEB_NAMES = [
    # Priority Requested & Top Creators
    "Gautam Gulati", "Bhuvan Bam", "Ashish Chanchlani", "CarryMinati (Ajey Nagar)",
    "MrBeast (Jimmy Donaldson)", "Cristiano Ronaldo", "Virat Kohli", "MS Dhoni",
    "Rohit Sharma", "Lionel Messi", "Samay Raina", "Tanmay Bhat", "Zakir Khan",
    "Abhishek Upmanyu", "Prajakta Koli", "Ranveer Allahbadia", "Raj Shamani",
    "Techno Gamerz (Ujjwal)", "Triggered Insaan (Nischay)", "Mythpat (Mithilesh)",
    "Sourav Joshi", "Flying Beast (Gaurav)", "Elvish Yadav", "Munawar Faruqui",
    "Fukra Insaan (Abhishek)", " Harsh Beniwal", "Amit Bhadana", "Round2Hell (Zayn)",
    "Round2Hell (Nazim)", "Round2Hell (Wasim)", "Be YouNick (Nikunj)", "Mumbiker Nikhil",
    "Jatt Prabhjot", "JS Films (Jasminder)", "MSK (Mohd Salim Khan)", "Rohan Joshi",
    "Gursimran Khamba", "Ashish Shakya", "Kanan Gill", "Biswa Kalyan Rath",
    "Kenny Sebastian", "Anubhav Singh Bassi", "Akash Gupta", "Rahul Subramanian",
    "Kumar Varun", "Nirmal Pillai", "Urooj Ashfaq", "Sumukhi Suresh",
    "Mallika Dua", "Kusha Kapila", "Dolly Singh", "Komal Pandey",
    "Siddharth Batra", "Ankush Bahuguna", "Sejal Kumar", "MostlySane",
    "Slayy Point (Abhyudaya)", "Slayy Point (Gautami)", "Thugesh (Mahesh)", "Lakshay Chaudhary",
    "Samrat Bhai", "Dhruv Rathee", "Nitish Rajput", "Abhi and Niyu",
    "Soch by Mohak", "Gaurav Thakur", "Ankur Warikoo", "Akshat Shrivastava",
    "Sharan Hegde", "Rachana Ranade", "Pranjal Kamra", "Neha Nagar",
    "Labour Law Advisor (Mandeep)", "Technical Guruji (Gaurav)", "Trakin Tech (Arun)",
    "Tech Burner (Shlok)", "Gyan Therapy (Rakesh)", "Geekyranjit", "Beebom (Rupesh)",
    "Physics Wallah (Alakh Pandey)", "Aman Dhattarwal", "Shradha Khapra", "Striver (Raj Vikramaditya)",
    "Love Babbar", "Harry (CodeWithHarry)", "Hitesh Choudhary", "Kunal Kushwaha",
    "Tanay Pratap", "Ishan Sharma", "ezSnippet (Neeraj Walia)", "Harkirat Singh",
    "Sandeep Maheshwari", "Vivek Bindra", "Sonu Sharma", "Prafull Billore",

    # Indian Cinema (Bollywood, Tollywood, Kollywood, Sandalwood, Mollywood)
    "Shah Rukh Khan", "Salman Khan", "Aamir Khan", "Akshay Kumar",
    "Hrithik Roshan", "Ajay Devgn", "Ranbir Kapoor", "Ranveer Singh",
    "Vicky Kaushal", "Shahid Kapoor", "Varun Dhawan", "Sidharth Malhotra",
    "Tiger Shroff", "Kartik Aaryan", "Ayushmann Khurrana", "Rajkummar Rao",
    "Pankaj Tripathi", "Manoj Bajpayee", "Nawazuddin Siddiqui", "Irrfan Khan",
    "Amitabh Bachchan", "Dharmendra", "Anil Kapoor", "Jackie Shroff",
    "Sanjay Dutt", "Suniel Shetty", "Saif Ali Khan", "John Abraham",
    "Emraan Hashmi", "Randeep Hooda", "Vidyut Jammwal", "Sonu Sood",
    "Bobby Deol", "Sunny Deol", "Abhishek Bachchan", "Arjun Kapoor",
    "Aditya Roy Kapur", "Ishaan Khatter", "Siddhant Chaturvedi", "Triptii Dimri",
    "Alia Bhatt", "Deepika Padukone", "Priyanka Chopra", "Katrina Kaif",
    "Kareena Kapoor", "Anushka Sharma", "Shraddha Kapoor", "Kiara Advani",
    "Kriti Sanon", "Disha Patani", "Janhvi Kapoor", "Sara Ali Khan",
    "Ananya Panday", "Bhumi Pednekar", "Taapsee Pannu", "Yami Gautam",
    "Mrunal Thakur", "Nora Fatehi", "Jacqueline Fernandez", "Tamannaah Bhatia",
    "Kajal Aggarwal", "Rakul Preet Singh", "Samantha Ruth Prabhu", "Rashmika Mandanna",
    "Sai Pallavi", "Nayanthara", "Trisha Krishnan", "Keerthy Suresh",
    "Pooja Hegde", "Anushka Shetty", "Shruti Haasan", "Nithya Menen",
    "Nazriya Nazim", "Parvathy Thiruvothu", "Aishwarya Lekshmi", "Malavika Mohanan",
    "Allu Arjun", "Prabhas", "Mahesh Babu", "Jr NTR",
    "Ram Charan", "Nani", "Vijay Deverakonda", "Naga Chaitanya",
    "Ravi Teja", "Chiranjeevi", "Pawan Kalyan", "Nandamuri Balakrishna",
    "Venkatesh Daggubati", "Rana Daggubati", "Akhil Akkineni", "Varun Tej",
    "Vijay Thalapathy", "Ajith Kumar", "Rajinikanth", "Kamal Haasan",
    "Suriya", "Karthi", "Dhanush", "Vikram",
    "Sivakarthikeyan", "Vijay Sethupathi", "Jayam Ravi", "Vishal",
    "Silambarasan", "Arya", "Jiiva", "Madhavan",
    "Yash", "Rishab Shetty", "Rakshit Shetty", "Kiccha Sudeep",
    "Darshan Thoogudeepa", "Puneeth Rajkumar", "Shiva Rajkumar", "Upendra",
    "Ganesh", "Dhananjaya", "Sriimurali", "Diganth",
    "Mohanlal", "Mammootty", "Fahadh Faasil", "Dulquer Salmaan",
    "Prithviraj Sukumaran", "Tovino Thomas", "Nivin Pauly", "Asif Ali",
    "Kunchacko Boban", "Basil Joseph", "Unni Mukundan", "Shane Nigam",
    "Diljit Dosanjh", "Gippy Grewal", "Ammy Virk", "Binnu Dhillon",
    "Parmish Verma", "Jassie Gill", "Tarsem Jassar", "Ranjit Bawa",
    "Sonam Bajwa", "Neeru Bajwa", "Sargun Mehta", "Shehnaaz Gill",
    "Sidharth Shukla", "Asim Riaz", "Karan Kundrra", "Tejasswi Prakash",
    "Aly Goni", "Jasmin Bhasin", "Rubina Dilaik", "Abhinav Shukla",
    "Kapil Sharma", "Sunil Grover", "Krushna Abhishek", "Bharti Singh",

    # Indian & Global Cricket
    "Sachin Tendulkar", "Sourav Ganguly", "Rahul Dravid", "VVS Laxman",
    "Virender Sehwag", "Yuvraj Singh", "Harbhajan Singh", "Zaheer Khan",
    "Gautam Gambhir", "Suresh Raina", "Ravichandran Ashwin", "Ravindra Jadeja",
    "Hardik Pandya", "Krunal Pandya", "Jasprit Bumrah", "Mohammed Shami",
    "Mohammed Siraj", "Bhuvneshwar Kumar", "Ishant Sharma", "Umesh Yadav",
    "KL Rahul", "Shubman Gill", "Rishabh Pant", "Shreyas Iyer",
    "Suryakumar Yadav", "Sanju Samson", "Ishan Kishan", "Ruturaj Gaikwad",
    "Yashasvi Jaiswal", "Rinku Singh", "Tilak Varma", "Abhishek Sharma",
    "Shivam Dube", "Axar Patel", "Kuldeep Yadav", "Yuzvendra Chahal",
    "Arshdeep Singh", "Ravi Bishnoi", "Washington Sundar", "Shardul Thakur",
    "Deepak Chahar", "Rahul Chahar", "Prithvi Shaw", "Devdutt Padikkal",
    "Sarfaraz Khan", "Dhruv Jurel", "Nitish Kumar Reddy", "Harshit Rana",
    "Mayank Yadav", "Umran Malik", "Avesh Khan", "Mukesh Kumar",
    "Smriti Mandhana", "Harmanpreet Kaur", "Jemimah Rodrigues", "Shafali Verma",
    "Deepti Sharma", "Richa Ghosh", "Renuka Singh", "Radha Yadav",
    "Mithali Raj", "Jhulan Goswami", "Ellyse Perry", "Meg Lanning",
    "Alyssa Healy", "Beth Mooney", "Ashleigh Gardner", "Sophie Ecclestone",
    "AB de Villiers", "Chris Gayle", "Faf du Plessis", "Quinton de Kock",
    "David Miller", "Kagiso Rabada", "Anrich Nortje", "Aiden Markram",
    "Heinrich Klaasen", "Tristan Stubbs", "Marco Jansen", "Dale Steyn",
    "Pat Cummins", "Mitchell Starc", "Josh Hazlewood", "Steve Smith",
    "David Warner", "Glenn Maxwell", "Travis Head", "Marnus Labuschagne",
    "Mitchell Marsh", "Marcus Stoinis", "Adam Zampa", "Cameron Green",
    "Kane Williamson", "Trent Boult", "Tim Southee", "Devon Conway",
    "Rachin Ravindra", "Daryl Mitchell", "Mitchell Santner", "Glenn Phillips",
    "Ben Stokes", "Joe Root", "Jos Buttler", "Jofra Archer",
    "Mark Wood", "Jonny Bairstow", "Harry Brook", "Phil Salt",
    "Sam Curran", "Liam Livingstone", "Moeen Ali", "Adil Rashid",
    "Babar Azam", "Shaheen Afridi", "Mohammad Rizwan", "Naseem Shah",
    "Rashid Khan", "Mohammad Nabi", "Rahmanullah Gurbaz", "Noor Ahmad",
    "Wanindu Hasaranga", "Matheesha Pathirana", "Maheesh Theekshana", "Pathum Nissanka",
    "Shakib Al Hasan", "Mustafizur Rahman", "Litton Das", "Nicholas Pooran",
    "Andre Russell", "Sunil Narine", "Kieron Pollard", "Rovman Powell",

    # Football, Tennis, F1, Olympics & Global Sports
    "Neymar Jr", "Kylian Mbappe", "Erling Haaland", "Jude Bellingham",
    "Vinicius Junior", "Rodrygo", "Luka Modric", "Toni Kroos",
    "Karim Benzema", "Sergio Ramos", "Marcelo", "Casemiro",
    "Kevin De Bruyne", "Phil Foden", "Rodri", "Bernardo Silva",
    "Mohamed Salah", "Virgil van Dijk", "Trent Alexander-Arnold", "Alisson Becker",
    "Bukayo Saka", "Martin Odegaard", "Declan Rice", "William Saliba",
    "Cole Palmer", "Bruno Fernandes", "Marcus Rashford", "Wayne Rooney",
    "David Beckham", "Zinedine Zidane", "Ronaldinho", "Ronaldo Nazario",
    "Kaka", "Roberto Carlos", "Paolo Maldini", "Gianluigi Buffon",
    "Robert Lewandowski", "Lamine Yamal", "Pedri", "Gavi",
    "Harry Kane", "Jamal Musiala", "Manuel Neuer", "Thomas Muller",
    "Son Heung-min", "Zlatan Ibrahimovic", "Luis Suarez", "Antoine Griezmann",
    "Sunil Chhetri", "Gurpreet Singh Sandhu", "Sandesh Jhingan", "Sahal Abdul Samad",
    "Lallianzuala Chhangte", "Anirudh Thapa", "Manvir Singh", "Brandon Fernandes",
    "LeBron James", "Stephen Curry", "Kevin Durant", "Giannis Antetokounmpo",
    "Nikola Jokic", "Luka Doncic", "Jayson Tatum", "Anthony Edwards",
    "Kyrie Irving", "Kobe Bryant", "Michael Jordan", "Shaquille O'Neal",
    "Lewis Hamilton", "Max Verstappen", "Charles Leclerc", "Lando Norris",
    "Carlos Sainz", "Fernando Alonso", "George Russell", "Oscar Piastri",
    "Sergio Perez", "Daniel Ricciardo", "Sebastian Vettel", "Michael Schumacher",
    "Novak Djokovic", "Roger Federer", "Rafael Nadal", "Carlos Alcaraz",
    "Jannik Sinner", "Daniil Medvedev", "Alexander Zverev", "Stefanos Tsitsipas",
    "Iga Swiatek", "Aryna Sabalenka", "Coco Gauff", "Elena Rybakina",
    "Serena Williams", "Maria Sharapova", "Sania Mirza", "Rohan Bopanna",
    "Neeraj Chopra", "PV Sindhu", "Lakshya Sen", "Kidambi Srikanth",
    "Satwiksairaj Rankireddy", "Chirag Shetty", "HS Prannoy", "Saina Nehwal",
    "Manu Bhaker", "Sarabjot Singh", "Swapnil Kusale", "Aman Sehrawat",
    "Bajrang Punia", "Vinesh Phogat", "Sakshi Malik", "Mirabai Chanu",
    "Lovlina Borgohain", "Nikhat Zareen", "Mary Kom", "Abhinav Bindra",
    "Viswanathan Anand", "Gukesh Dommaraju", "R Praggnanandhaa", "Arjun Erigaisi",
    "Vidit Gujrathi", "Koneru Humpy", "Vaishali Rameshbabu", "Magnus Carlsen",
    "Hikaru Nakamura", "Fabiano Caruana", "Usain Bolt", "Michael Phelps",
    "Simone Biles", "Tiger Woods", "Conor McGregor", "Khabib Nurmagomedov",
    "Islam Makhachev", "Jon Jones", "John Cena", "Roman Reigns",
    "Brock Lesnar", "The Undertaker", "Triple H", "Randy Orton",

    # Indian & Global Music Artists
    "Arijit Singh", "Shreya Ghoshal", "Sonu Nigam", "Sunidhi Chauhan",
    "AR Rahman", "Anirudh Ravichander", "Pritam", "Amit Trivedi",
    "Vishal Dadlani", "Shekhar Ravjiani", "Shankar Mahadevan", "Ehsaan Noorani",
    "Loy Mendonsa", "KK (Krishnakumar)", "Mohit Chauhan", "Atif Aslam",
    "Rahat Fateh Ali Khan", "Jubin Nautiyal", "Darshan Raval", "Armaan Malik",
    "Amaal Mallik", "Mithoon", "Sachet Tandon", "Parampara Tandon",
    "B Praak", "Jaani", "Vishal Mishra", "Anuv Jain",
    "Prateek Kuhad", "Ritviz", "Nucleya", "Zaeden",
    "King (Arpan Kumar)", "Dino James", "MC Stan", "Divine (Vivian)",
    "Naezy", "Raftaar", "Badshah", "Yo Yo Honey Singh",
    "Ikka", "KR$NA", "Seedhe Maut (Encore)", "Seedhe Maut (Calm)",
    "Brodha V", "Hanumankind", "AP Dhillon", "Gurinder Gill",
    "Shubh", "Karan Aujla", "Sidhu Moose Wala", "Guru Randhawa",
    "Harrdy Sandhu", "Jass Manak", "Maninder Buttar", "Bebe Rexha",
    "Neha Kakkar", "Tony Kakkar", "Tulsi Kumar", "Dhvani Bhanushali",
    "Jonita Gandhi", "Shilpa Rao", "Monali Thakur", "Palak Muchhal",
    "Kanika Kapoor", "Jasmine Sandlas", "Sunanda Sharma", "Nimrat Khaira",
    "Sid Sriram", "Devi Sri Prasad", "Thaman S", "MM Keeravani",
    "Harris Jayaraj", "Yuvan Shankar Raja", "GV Prakash Kumar", "Santhosh Narayanan",
    "Taylor Swift", "Selena Gomez", "Justin Bieber", "Ariana Grande",
    "The Weeknd", "Drake", "Eminem", "Kendrick Lamar",
    "J Cole", "Travis Scott", "Post Malone", "Bruno Mars",
    "Ed Sheeran", "Shawn Mendes", "Charlie Puth", "Harry Styles",
    "Zayn Malik", "Dua Lipa", "Billie Eilish", "Olivia Rodrigo",
    "Sabrina Carpenter", "Dua Lipa (UK)", "Camila Cabello", "Rihanna",
    "Beyonce", "Shakira", "Lady Gaga", "Katy Perry",
    "Adele", "Coldplay (Chris Martin)", "Imagine Dragons (Dan)", "Alan Walker",
    "Marshmello", "Martin Garrix", "David Guetta", "Calvin Harris",
    "The Chainsmokers (Drew)", "DJ Snake", "Zedd", "Kygo",
    "BTS (Jungkook)", "BTS (V)", "BTS (Jimin)", "BTS (RM)",
    "BTS (Suga)", "BTS (Jin)", "BTS (J-Hope)", "Blackpink (Lisa)",
    "Blackpink (Jennie)", "Blackpink (Rose)", "Blackpink (Jisoo)", "Stray Kids (Bang Chan)",

    # Hollywood Actors & Directors
    "Robert Downey Jr", "Chris Evans", "Chris Hemsworth", "Mark Ruffalo",
    "Scarlett Johansson", "Jeremy Renner", "Tom Holland", "Benedict Cumberbatch",
    "Chadwick Boseman", "Paul Rudd", "Elizabeth Olsen", "Sebastian Stan",
    "Anthony Mackie", "Tom Hiddleston", "Chris Pratt", "Zoe Saldana",
    "Bradley Cooper", "Vin Diesel", "Dave Bautista", "Josh Brolin",
    "Ryan Reynolds", "Hugh Jackman", "Andrew Garfield", "Tobey Maguire",
    "Henry Cavill", "Ben Affleck", "Gal Gadot", "Jason Momoa",
    "Ezra Miller", "Robert Pattinson", "Christian Bale", "Heath Ledger",
    "Joaquin Phoenix", "Cillian Murphy", "Tom Hardy", "Anne Hathaway",
    "Leonardo DiCaprio", "Brad Pitt", "Tom Cruise", "Will Smith",
    "Dwayne Johnson", "Keanu Reeves", "Johnny Depp", "Matt Damon",
    "George Clooney", "Denzel Washington", "Morgan Freeman", "Samuel L Jackson",
    "Al Pacino", "Robert De Niro", "Ryan Gosling", "Emma Stone",
    "Margot Robbie", "Zendaya", "Timothee Chalamet", "Florence Pugh",
    "Austin Butler", "Jacob Elordi", "Sydney Sweeney", "Jenna Ortega",
    "Millie Bobby Brown", "Finn Wolfhard", "Noah Schnapp", "Sadie Sink",
    "Emma Watson", "Daniel Radcliffe", "Rupert Grint", "Tom Felton",
    "Natalie Portman", "Anne Hathaway (NY)", "Jennifer Lawrence", "Gal Gadot (IL)",
    "Pedro Pascal", "Bella Ramsey", "Oscar Isaac", "Ethan Hawke",
    "Christopher Nolan", "Steven Spielberg", "Quentin Tarantino", "Martin Scorsese",
    "James Cameron", "Denis Villeneuve", "SS Rajamouli", "Mani Ratnam",

    # International Creators, Streamers & Tech Leaders
    "IShowSpeed", "Kai Cenat", "PewDiePie", "Markiplier",
    "Jacksepticeye", "DanTDM", "Dream", "Technoblade",
    "TommyInnit", "Ninja", "Shroud", "Pokimane",
    "Valkyrae", "Sykkuno", "Ludwig", "xQc",
    "MoistCr1TiKaL", "Logan Paul", "Jake Paul", "KSI",
    "Miniminter", "Zerkaa", "TBJZL", "Behzinga",
    "Vikkstar123", "W2S (Harry Lewis)", "MKBHD (Marques Brownlee)", "Linus Sebastian",
    "Mrwhosetheboss (Arun)", "Dave2D", "Unbox Therapy (Lew)", "JerryRigEverything",
    "Veritasium (Derek)", "Vsauce (Michael)", "SmarterEveryDay (Destin)", "Mark Rober",
    "3Blue1Brown (Grant)", "Lex Fridman", "Joe Rogan", "Andrew Huberman",
    "Ali Abdaal", "Matt D'Avella", "Casey Neistat", "Peter McKinnon",
    "Elon Musk", "Sundar Pichai", "Satya Nadella", "Tim Cook",
    "Jensen Huang", "Sam Altman", "Mark Zuckerberg", "Bill Gates",
    "Jeff Bezos", "Ratan Tata", "Mukesh Ambani", "Nandan Nilekani",
    "NR Narayana Murthy", "Azim Premji", "Nithin Kamath", "Nikhil Kamath",
    "Kunal Shah", "Deepinder Goyal", "Bhavish Aggarwal", "Falguni Nayar",
    "Peyush Bansal", "Aman Gupta", "Vineeta Singh", "Namita Thapar",
    "Anupam Mittal", "Ghazal Alagh", "Ritesh Agarwal", "Byju Raveendran",
    "Sachin Bansal", "Binny Bansal", "Vijay Shekhar Sharma", "Sriharsha Majety"
]

ACHIEVEMENTS_POOL = [
    ("Hackathon Winner", "Technical", "1st Place – Inter-University CodeSprint 2026"),
    ("Research Publication", "Academic", "Published IEEE Student Paper on Applied AI"),
    ("Sports Captain", "Sports", "University Gold Medalist – Inter-College Athletics"),
    ("Cloud Certified", "Certification", "AWS Certified Cloud Practitioner"),
    ("Cultural Fest Lead", "Leadership", "Best Event Coordinator – Annual Tech & Cultural Fest"),
    ("Startup Pitch Finalist", "Entrepreneurship", "Top 3 – National Campus Innovation Challenge"),
    ("Open Source Contributor", "Technical", "Merged 15+ PRs in University Open-Source Club"),
    ("Case Study Champion", "Academic", "Winner – National B-School Strategy Case Competition"),
]

def build_database(seed=42):
    np.random.seed(seed)
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.executescript("""
    DROP TABLE IF EXISTS achievements;
    DROP TABLE IF EXISTS subject_records;
    DROP TABLE IF EXISTS students;
    DROP TABLE IF EXISTS teachers;
    DROP TABLE IF EXISTS departments;

    CREATE TABLE departments (
        dept_code TEXT PRIMARY KEY,
        dept_name TEXT NOT NULL,
        hod_id TEXT UNIQUE NOT NULL,
        hod_name TEXT NOT NULL,
        hod_email TEXT NOT NULL
    );

    CREATE TABLE teachers (
        teacher_id TEXT PRIMARY KEY,
        teacher_name TEXT NOT NULL,
        dept_code TEXT NOT NULL,
        subject_code TEXT NOT NULL,
        subject_name TEXT NOT NULL,
        FOREIGN KEY (dept_code) REFERENCES departments(dept_code)
    );

    CREATE TABLE students (
        student_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        dept_code TEXT NOT NULL,
        year_of_study TEXT NOT NULL,
        semester INTEGER NOT NULL,
        prev_cgpa REAL NOT NULL,
        lms_logins_weekly INTEGER NOT NULL,
        study_hours_daily REAL NOT NULL,
        FOREIGN KEY (dept_code) REFERENCES departments(dept_code)
    );

    CREATE TABLE subject_records (
        record_id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        teacher_id TEXT NOT NULL,
        subject_code TEXT NOT NULL,
        subject_name TEXT NOT NULL,
        attendance_pct REAL NOT NULL,
        internal_1 REAL NOT NULL,
        internal_2 REAL NOT NULL,
        lab_score REAL NOT NULL,
        assignment_score REAL NOT NULL,
        late_submissions INTEGER NOT NULL,
        FOREIGN KEY (student_id) REFERENCES students(student_id),
        FOREIGN KEY (teacher_id) REFERENCES teachers(teacher_id)
    );

    CREATE TABLE achievements (
        ach_id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        title TEXT NOT NULL,
        category TEXT NOT NULL,
        description TEXT NOT NULL,
        year INTEGER NOT NULL,
        FOREIGN KEY (student_id) REFERENCES students(student_id)
    );
    """)

    cur.executemany("INSERT INTO departments VALUES (?, ?, ?, ?, ?)", DEPARTMENTS)
    cur.executemany("INSERT INTO teachers VALUES (?, ?, ?, ?, ?)", TEACHERS)

    total_students = sum(sum(yr.values()) for yr in EXACT_INTAKE.values())

    # Clean whitespace and guarantee strictly unique names
    clean_unique_names = list(dict.fromkeys([n.strip() for n in UNIQUE_CELEB_NAMES]))
    assert len(clean_unique_names) >= total_students, f"Need {total_students} unique names, got {len(clean_unique_names)}"
    selected_names = clean_unique_names[:total_students]

    teachers_by_dept = {}
    for t in TEACHERS:
        teachers_by_dept.setdefault(t[2], []).append(t)

    students_rows = []
    subject_rows = []
    ach_rows = []
    name_idx = 0

    year_labels = {1: "1st Year", 2: "2nd Year", 3: "3rd Year"}
    year_sems = {1: [1, 2], 2: [3, 4], 3: [5, 6]}
    batch_prefix = {1: "26", 2: "25", 3: "24"}

    for dept, year_counts in EXACT_INTAKE.items():
        profile = DEPT_BASELINES[dept]
        for yr, count in year_counts.items():
            for idx in range(1, count + 1):
                sid = f"{dept}{batch_prefix[yr]}_{yr * 1000 + idx}"
                name = selected_names[name_idx]
                name_idx += 1

                sem = int(np.random.choice(year_sems[yr]))
                prev_cgpa = float(np.clip(np.random.normal(profile["base_cgpa"], 1.25), 4.0, 9.9).round(2))
                lms_logins = int(np.clip(np.random.normal(9, 4), 0, 25))
                study_hrs = float(np.clip(np.random.normal(2.8, 1.2), 0.5, 7.0).round(1))

                students_rows.append((sid, name, dept, year_labels[yr], sem, prev_cgpa, lms_logins, study_hrs))

                base_att = np.random.normal(profile["base_att"], 13)
                base_int = np.random.normal(profile["base_int"], 4.4)

                for t in teachers_by_dept[dept]:
                    t_id, _, _, sub_code, sub_name = t
                    att = float(np.clip(base_att + np.random.normal(0, 5), 35, 100).round(1))
                    i1 = float(np.clip(base_int + np.random.normal(0, 2.5), 4, 25).round(1))
                    i2 = float(np.clip(i1 + np.random.normal(0.5, 2.5), 4, 25).round(1))
                    lab = float(np.clip(np.random.normal(20, 3.8), 5, 25).round(1))
                    assign = float(np.clip(np.random.normal(8.0, 1.8), 2, 10).round(1))
                    late = int(np.random.poisson(1.8))
                    subject_rows.append((sid, t_id, sub_code, sub_name, att, i1, i2, lab, assign, late))

                if np.random.rand() < 0.65:
                    chosen_idx = np.random.choice(len(ACHIEVEMENTS_POOL), size=np.random.choice([1, 2]), replace=False)
                    for a_idx in chosen_idx:
                        title, cat, desc = ACHIEVEMENTS_POOL[a_idx]
                        ach_rows.append((sid, title, cat, desc, 2026))

    cur.executemany("INSERT INTO students VALUES (?, ?, ?, ?, ?, ?, ?, ?)", students_rows)
    cur.executemany(
        "INSERT INTO subject_records (student_id, teacher_id, subject_code, subject_name, attendance_pct, internal_1, internal_2, lab_score, assignment_score, late_submissions) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        subject_rows
    )
    cur.executemany(
        "INSERT INTO achievements (student_id, title, category, description, year) VALUES (?, ?, ?, ?, ?)",
        ach_rows
    )

    conn.commit()
    conn.close()

    print(f"Database rebuilt with {total_students} 100% UNIQUE student names (0 duplicates)!")
    for dept, yr_map in EXACT_INTAKE.items():
        print(f"  {dept:5s} -> 1st Yr: {yr_map[1]} | 2nd Yr: {yr_map[2]} | 3rd Yr: {yr_map[3]} (Total: {sum(yr_map.values())})")

if __name__ == "__main__":
    build_database()