import seaborn as sns
import matplotlib.pyplot as plt

def plot_data(data):
    sns.boxplot(x='performance', y='salary', data=data)
    plt.savefig('images/salary_vs_performance.png')
    plt.show()