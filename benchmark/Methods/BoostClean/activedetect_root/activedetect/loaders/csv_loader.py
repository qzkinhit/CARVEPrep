import csv
import numpy as np

class CSVLoader:
	"""Load CSV files with explicit or inferred parsing settings."""

	def __init__(self, delimiter=None, quotechar=None):
		"""Set the delimiter and quote character candidates."""
		self.DELIMITERS = [',', '\n',]
		self.QUOTECHAR = ['"', "'", '|', ':']

		if delimiter != None:
			self.DELIMITERS = [delimiter]

		if quotechar != None:
			self.QUOTECHAR = [quotechar]


	def __load(self, fname, delimiter, quotechar):
		"""Parse the file with one delimiter and quote character."""
		with open(fname,'r') as file:
			try:
				return [r for r in csv.reader(file, 
							  delimiter=delimiter, 
							  quotechar=quotechar)]
			except:
				return None

		return None


	def __score(self,parsed_file):
		"""Score a parse by the variance of row lengths."""
		lstcount = [len([r for r in row if r.strip() != '']) for row in parsed_file]
		rowstd = np.std(lstcount)

		if len(parsed_file[0]) == 1:
			return float("inf")
		else:
			return rowstd


	def loadFile(self, fname):
		"""Return the rows from the selected parse."""
		parsed_files = []

		for delimiter in self.DELIMITERS:
			for quotechar in self.QUOTECHAR:
				loaded = self.__load(fname, delimiter, quotechar)
				if not loaded == None:
					parsed_files.append(((delimiter,quotechar), loaded))

		scored_parses = [(self.__score(p[1]), p[0], p[1]) for p in parsed_files]

		scored_parses.sort()

		self.delim = scored_parses[0][1]

		# Fall back to space-separated fields.
		if len(scored_parses[0][2][0]) == 1:
			return self.__load(fname, ' ', '"')
		else:
			return scored_parses[0][2]


