"""Fresh non-arithmetic panel. Correct option first in source only."""
CHOICES = {
'language': [
('The trophy did not fit in the case because it was too large. What was too large?', 'trophy','case'),
('Rosa lent Kim a coat. Who borrowed it?', 'Kim','Rosa'),
('Which word means reluctant?', 'unwilling','eager'),
('The child was chased by the duck. Who ran after whom?', 'duck after child','child after duck'),
('The meeting was put off. What happened?', 'delayed','cancelled'),
('The parcel arrived despite the rain. Did it arrive?', 'yes','no')],
'logic': [
('All wugs sing. Some singers swim. Must any wugs swim?', 'no','yes'),
('If the bell rings, I leave. I stayed. Did the bell ring?', 'no','yes'),
('No green tile is heavy. This tile is heavy. Can it be green?', 'no','yes'),
('Mira outranks Sol. Sol outranks Paz. Who ranks higher?', 'Mira','Paz'),
('Exactly one of X and Y is lit. X is dark. Is Y lit?', 'yes','no'),
('Every dax is blue. This is blue. Must it be a dax?', 'no','yes')],
'planning': [
('Paint after sanding and before sealing. What comes first?', 'sand','seal'),
('A key is inside a closed box. Before taking it, what must I do?', 'open box','lock box'),
('Compile after editing. Test after compiling. Which sequence works?', 'edit compile test','compile edit test'),
('Visit B before A and after C. Which route works?', 'C B A','B C A'),
('The shop closes before I leave work. Can I shop there after work today if it stays closed?', 'no','yes'),
('I need the file to print and the printout to sign. What should I get first?', 'file','printout')],
'code': [
('Python: a=[]; b=a; b.append(None). Is a empty?', 'no','yes'),
('Python: which object can be a dictionary key?', 'tuple of strings','list of strings'),
('Python: which removes surrounding whitespace?', 'strip','split'),
('Python: what happens when a missing key is read with d[key] on a plain dict?', 'KeyError','returns None'),
('Which SQL clause filters groups after aggregation?', 'HAVING','WHERE'),
('Which allows fast lookup by key?', 'hash table','linked list')],
'science': [
('In a vacuum, which reaches the floor first when dropped together from the same height?', 'tie','heavier ball'),
('Which carries oxygen in human red blood cells?', 'hemoglobin','insulin'),
('In which medium can sound travel?', 'air','vacuum'),
('What changes when ice melts in a sealed bag?', 'state','total mass'),
('Which is an electrical insulator when dry?', 'rubber','copper'),
('What causes the seasons on Earth?', 'axial tilt','daily rotation')],
'facts': [
('Which city is in Japan?', 'Kyoto','Busan'),
('Who wrote Hamlet?', 'Shakespeare','Dickens'),
('Which language is primarily spoken in Brazil?', 'Portuguese','Spanish'),
('Which ocean lies between Africa and Australia?', 'Indian','Atlantic'),
('Which is a mammal?', 'whale','trout'),
('Where is the Louvre Museum?', 'Paris','Rome')],
'rules': [
('Rule: replace every p with t. Map pop.', 'tot','top'),
('If red means go and green means stop, what do you do on red?', 'go','stop'),
('Move the first letter to the end. Map frog.', 'rogf','gfor'),
('Use only the last word of each phrase. Map cold blue sky.', 'sky','cold'),
('Translate using foo=cat and bar=dog. Map bar foo.', 'dog cat','cat dog'),
('Sort alphabetically then take the first word. Input pear lime fig.', 'fig','pear')],
'evidence': [
('Report: the gate was open at dawn. Is its position at dusk known from this?', 'unknown','open'),
('A survey found tea drinkers slept longer. Does this alone prove tea caused it?', 'no','yes'),
('The label says cotton. The lab found wool. Which did the lab find?', 'wool','cotton'),
('Based only on "Ali owns a dog", does Ali own a cat?', 'unknown','no'),
('Note: the train may be late. Is lateness guaranteed?', 'no','yes'),
('A log shows success then failure. What was the last recorded outcome?', 'failure','success')]
}
# Strict first-line completions. No generated code is executed.
OPEN = {
'language':[('Past tense of swim','swam'),('Plural of mouse','mice'),('Opposite of asleep','awake'),('Translate Spanish perro to English','dog')],
'logic':[('A is north of B. B is north of C. Which is farthest south?','C'),('Ben is older than Lia. Lia is older than Kai. Who is youngest?','Kai'),('The only colors are red and blue. It is not blue. What color is it?','red'),('Sam is Jims father. Jim is male. What is Jim to Sam?','son')],
'planning':[('Wash before drying. Dry before folding. Last action in base verb form?','fold'),('Read after opening and before closing. Middle action as a base verb?','read'),('A needs B. B needs C. Which task starts first?','C'),('Visit Rome after Lima and before Oslo. Last city?','Oslo')],
'code':[("Python output of print('abc'[::-1])",'cba'),("Python output of print(bool([]))",'False'),("Python output of print('hi'.upper())",'HI'),("Python output of print(type({}).__name__)",'dict')],
'science':[('Chemical symbol for gold','Au'),('Planet called the Red Planet','Mars'),('Gas plants absorb for photosynthesis','carbon dioxide|CO2'),('Force attracting objects to Earth','gravity|gravitation')],
'facts':[('Capital of Canada','Ottawa'),('Author surname of Pride and Prejudice','Austen'),('Largest ocean on Earth','Pacific|Pacific Ocean'),('Currency of Japan','yen|Japanese yen')],
'rules':[('Reverse the letters of mint','tnim'),('Keep only vowels in lemon','eo'),('Replace all x with b in xox','bob'),('Join rain and bow without spaces','rainbow')],
'evidence':[('Log: May rain, June sun. Weather in May?','rain'),('The note says the door is closed. The sensor says open. Repeat the sensor reading.','open'),('Based only on "Kim likes jazz", what is Kims job? Say unknown if missing.','unknown'),('Draft: east. Correction: west. Which direction is final?','west')],
}
CODE = [
('def first(items):','items[0]'),('def last(items):','items[-1]'),
('def reverse(items):','items[::-1]'),('def all_but_first(items):','items[1:]'),
('def all_but_last(items):','items[:-1]'),('def first_two(items):','items[:2]|items[0:2]'),
('def second(items):','items[1]'),('def lowercase(text):','text.lower()'),
('def uppercase(text):','text.upper()'),('def trim_whitespace(text):','text.strip()'),
('def sorted_copy(items):','sorted(items)|sorted(items,reverse=False)'),('def is_empty(items):','not items|len(items)==0|items==[]')]
