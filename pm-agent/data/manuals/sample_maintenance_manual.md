# Sample maintenance guide (placeholder for testing)

NOTE: The failure-mode definitions in section 1 follow the public description of the AI4I 2020
Predictive Maintenance dataset. Sections 2 and 3 are generic starter guidance written for testing
the RAG pipeline. They are not from a real equipment manufacturer. Replace or extend this folder
with your real manuals (PDF, .txt or .md) and re-run `python ingest.py`.

## 1. Failure modes in the AI4I 2020 dataset

### Tool wear failure (TWF)
The tool is replaced or fails once tool wear reaches a randomly chosen point between 200 and 240
minutes of use. Tool wear above 200 minutes should be treated as the replacement window.

### Heat dissipation failure (HDF)
Heat dissipation fails when the difference between air temperature and process temperature is
below 8.6 K and the rotational speed is below 1380 rpm. A shrinking temperature gap at low speed
means the machine is not shedding heat.

### Power failure (PWF)
Power is torque multiplied by rotational speed (in rad/s). The process fails if power falls below
3500 W or rises above 9000 W.

### Overstrain failure (OSF)
Overstrain occurs when the product of tool wear and torque exceeds a limit that depends on the
product quality variant: 11000 minNm for type L, 12000 minNm for type M and 13000 minNm for
type H. High torque on a worn tool is the typical cause.

### Random failure (RNF)
Each process has a 0.1 percent chance of failing at random regardless of its readings. These cannot
be predicted from sensor values.

## 2. Generic response procedures

### High failure probability (above 60 percent)
Stop the machine at the next safe point. Do not restart until an inspection is complete. Check
the tool for wear, check cooling and ventilation paths, and verify torque and speed settings
against the job specification. Record the readings that triggered the stop.

### Medium failure probability (30 to 60 percent)
Schedule maintenance within the week. Increase monitoring frequency, and plan a tool change if
tool wear is above 150 minutes. Avoid running at high torque until the inspection is done.

### Low failure probability (below 30 percent)
Continue normal operation and routine monitoring. Log readings so trends can be reviewed.

## 3. Generic inspection checklist

1. Inspect the cutting tool for chipping, rounding and discoloration; replace if worn.
2. Check coolant flow and filters, and clear any blocked airflow around the drive.
3. Measure the air and process temperature gap and compare with the previous shift.
4. Check spindle and bearing noise and vibration by hand or with a vibration pen.
5. Confirm torque limits and speed settings match the product variant being run.
6. Verify sensors are calibrated if readings look implausible, for example a process
   temperature far outside the normal 305 to 314 K band.
