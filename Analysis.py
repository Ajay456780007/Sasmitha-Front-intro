from Heterogenous_networks.Heterogenous_network1 import Heterogenous_IoT
from Heterogenous_networks.Heterogenous_network2 import Heterogenous_SocialMedia
from Heterogenous_networks.Heterogenous_network3 import Heterogenous_Cloud
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

class Analysis:

    def __init__(self):

        self.file_path ="Dataset/cloud_workload_dataset.csv"
        self.data = None
        self.encoded = None

    def Collect_data(self):
        iot = Heterogenous_IoT(self.file_path)
        iot_tasks = iot.Generate_data()

        social = Heterogenous_SocialMedia(self.file_path)
        social_tasks = social.Generate_data()

        cloud = Heterogenous_Cloud(self.file_path)
        cloud_tasks = cloud.Generate_data()

        self.data = pd.concat([iot_tasks,social_tasks,cloud_tasks])

    def Preprocessing(self):
        df = self.data.copy()

        df = df.reset_index(drop=True)
        label_encoder = LabelEncoder()

        df["Priority"] = label_encoder.fit_transform(df["Priority"])

        self.encoded =  df

        