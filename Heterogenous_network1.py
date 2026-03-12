import numpy as np
import pandas as pd

def cpu_to_cores(cpu_percent):

    if cpu_percent <= 30:
        return 2
    elif cpu_percent <= 60:
        return 4
    elif cpu_percent <= 85:
        return 8
    else:
        return 16

class Heterogenous_IoT:

    def __init__(self, file_path):
        self.file_path = file_path

    def Generate_data(self):

        tasks_list = []

        df = pd.read_csv(self.file_path)

        df = df[df["Data_Source"] == "IoT"]

        for i in range(df.shape[0]):

            new_data = df.iloc[i]

            cpu_cores = cpu_to_cores(new_data["CPU_Utilization (%)"])

            task_data = {

                "task_id": i,

                "Memory_Required": new_data["Memory_Consumption (MB)"],

                "Deadline_s": new_data["Task_Execution_Time (ms)"],

                "Waiting_Time": new_data["Task_Waiting_Time"],

                "Bandwidth_utilization": new_data["Network_Bandwidth_Utilization"],

                "CPU_cores": cpu_cores,

                "Active_users": new_data["Number_of_Active_Users"],

                "Priority": new_data["Job_Priority"]

            }

            tasks_list.append(task_data)

        print("IoT Tasks Loaded:", len(tasks_list))

        return tasks_list