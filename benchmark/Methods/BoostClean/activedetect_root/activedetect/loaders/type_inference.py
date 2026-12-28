import numpy as np

class LoLTypeInference:
	"""Infer a type for each column of a list of rows."""

	def __init__(self, cat_thresh=1000, 
					   num_thresh = 0.25, 
					   addr_thresh=0.25):
		"""Set the thresholds for categorical, numerical and address fields."""

		self.cat_thresh = cat_thresh
		self.num_thresh = num_thresh
		self.addr_thresh = addr_thresh


	def getDataTypes(self, data):
		"""Return one inferred type per column."""

		num_attributes = len(data[0])

		type_array = []

		for i in range(0, num_attributes):

			if self.__is_num(data, i):
				type_array.append('numerical')
			elif self.__is_cat(data, i):
				type_array.append('categorical')
			else:
				type_array.append('string')

		return type_array


	def __is_num(self, data, col):
		"""Check the fraction of values that parse as numbers."""
		float_count = 0.0
		for datum in data:
			try:
				float(datum[col].strip())
				float_count = float_count + 1.0
			except:
				pass

		return (float_count/len(data) > self.num_thresh)

	def __is_cat(self, data, col):
		"""Compare the number of repeated values with the categorical threshold."""
		counts = {}

		for datum in data:
			d = datum[col]

			if d not in counts:
				counts[d] = 0

			counts[d] = counts[d] + 1

		total = len([k for k in counts if counts[k] > 1])+0.0

		return (total < self.cat_thresh)


